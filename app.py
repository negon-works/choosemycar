import base64
import io
import os
import sqlite3
from functools import wraps
from pathlib import Path

import matplotlib
import pandas as pd
from flask import (
    Flask,
    abort,
    flash,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from werkzeug.security import check_password_hash, generate_password_hash

matplotlib.use("Agg")
import matplotlib.pyplot as plt

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "change-this-secret-key")

BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = BASE_DIR / "users.db"
DEFAULT_CSV_PATH = BASE_DIR / "8th SemPro 1.csv"

FEATURE_COLUMNS = ["price", "mileage", "life_span", "service_cost", "brand", "country"]
REQUIRED_CAR_FIELDS = ["car_name", "price", "brand", "country", "mileage", "service_cost", "life_span"]
NUMERIC_FIELDS = [
    "price",
    "engine_capacity",
    "cylinder",
    "horse_power",
    "top_speed",
    "mileage",
    "service_cost",
    "life_span",
]
CSV_COLUMN_MAP = {
    "car name": "car_name",
    "price": "price",
    "engine_capacity": "engine_capacity",
    "engine capacity": "engine_capacity",
    "cylinder": "cylinder",
    "horse_power": "horse_power",
    "horse power": "horse_power",
    "top_speed": "top_speed",
    "top speed": "top_speed",
    "seats": "seats",
    "brand": "brand",
    "country": "country",
    "mileage": "mileage",
    "service_cost": "service_cost",
    "service cost": "service_cost",
    "life_span": "life_span",
    "life span": "life_span",
    "mileage c": "mileage_category",
    "service_cost c": "service_cost_category",
    "service cost c": "service_cost_category",
    "life_span c": "life_span_category",
    "life span c": "life_span_category",
    "price c": "price_category",
}

DATA_CACHE = {
    "cars_df": None,
    "brands": None,
    "countries": None,
    "charts": {},
}


def get_db_connection():
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def invalidate_data_cache():
    DATA_CACHE["cars_df"] = None
    DATA_CACHE["brands"] = None
    DATA_CACHE["countries"] = None
    DATA_CACHE["charts"] = {}


def ensure_column(conn, table_name, column_name, definition):
    existing_columns = {
        row["name"] for row in conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    }
    if column_name not in existing_columns:
        conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {definition}")


def init_db():
    conn = get_db_connection()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE,
            email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'user',
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    ensure_column(conn, "users", "role", "TEXT NOT NULL DEFAULT 'user'")
    ensure_column(conn, "users", "created_at", "TEXT")
    conn.execute("UPDATE users SET created_at = CURRENT_TIMESTAMP WHERE created_at IS NULL")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS cars (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            car_name TEXT NOT NULL,
            price REAL NOT NULL,
            engine_capacity REAL,
            cylinder REAL,
            horse_power REAL,
            top_speed REAL,
            seats TEXT,
            brand TEXT NOT NULL,
            country TEXT NOT NULL,
            mileage REAL NOT NULL,
            service_cost REAL NOT NULL,
            life_span REAL NOT NULL,
            mileage_category TEXT,
            service_cost_category TEXT,
            life_span_category TEXT,
            price_category TEXT,
            created_by INTEGER,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(created_by) REFERENCES users(id)
        )
        """
    )

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS recommendation_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            recommended_car_id INTEGER,
            recommended_car_name TEXT NOT NULL,
            selected_region TEXT NOT NULL,
            preferred_brand TEXT,
            max_price REAL,
            min_mileage REAL,
            min_life_span REAL,
            max_service_cost REAL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(user_id) REFERENCES users(id),
            FOREIGN KEY(recommended_car_id) REFERENCES cars(id)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS bookings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            car_id INTEGER,
            car_name TEXT NOT NULL,
            preferred_date TEXT NOT NULL,
            preferred_time TEXT NOT NULL,
            phone TEXT NOT NULL,
            location TEXT NOT NULL,
            notes TEXT,
            status TEXT NOT NULL DEFAULT 'pending',
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT,
            FOREIGN KEY(user_id) REFERENCES users(id),
            FOREIGN KEY(car_id) REFERENCES cars(id)
        )
        """
    )
    conn.commit()
    conn.close()


def create_default_admin():
    conn = get_db_connection()
    admin = conn.execute("SELECT id FROM users WHERE role = 'admin' LIMIT 1").fetchone()
    if not admin:
        existing_admin_identity = conn.execute(
            """
            SELECT id
            FROM users
            WHERE lower(username) = 'admin' OR lower(email) = 'admin@carhub.local'
            LIMIT 1
            """
        ).fetchone()
        if existing_admin_identity:
            conn.execute(
                """
                UPDATE users
                SET role = 'admin',
                    password_hash = ?,
                    email = 'admin@carhub.local',
                    username = 'admin'
                WHERE id = ?
                """,
                (generate_password_hash("admin123"), existing_admin_identity["id"]),
            )
        else:
            conn.execute(
                """
                INSERT INTO users (username, email, password_hash, role, created_at)
                VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                """,
                (
                    "admin",
                    "admin@carhub.local",
                    generate_password_hash("admin123"),
                    "admin",
                ),
            )
        conn.commit()
    conn.close()


def normalize_text(value):
    if value is None:
        return ""
    return str(value).strip()


def normalize_lookup(value):
    return normalize_text(value).lower()


def parse_numeric(value):
    text = normalize_text(value).replace(",", "")
    if not text or text.lower() == "nan" or text == ".":
        return None
    return float(text)


def normalize_csv_columns(columns):
    normalized = []
    for column in columns:
        key = normalize_lookup(column).replace("_", " ")
        normalized.append(CSV_COLUMN_MAP.get(key, key.replace(" ", "_")))
    return normalized


def row_to_car_payload(row):
    payload = {}
    for field in [
        "car_name",
        "seats",
        "brand",
        "country",
        "mileage_category",
        "service_cost_category",
        "life_span_category",
        "price_category",
    ]:
        payload[field] = normalize_text(row.get(field))

    payload["brand"] = normalize_lookup(payload["brand"])
    payload["country"] = normalize_lookup(payload["country"])

    for field in NUMERIC_FIELDS:
        payload[field] = parse_numeric(row.get(field))
    return payload


def validate_car_payload(payload):
    missing_fields = []
    for field in REQUIRED_CAR_FIELDS:
        if payload.get(field) in (None, ""):
            missing_fields.append(field)
    return missing_fields


def insert_car(conn, payload, created_by=None):
    conn.execute(
        """
        INSERT INTO cars (
            car_name, price, engine_capacity, cylinder, horse_power, top_speed, seats,
            brand, country, mileage, service_cost, life_span,
            mileage_category, service_cost_category, life_span_category, price_category, created_by
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            payload["car_name"],
            payload["price"],
            payload["engine_capacity"],
            payload["cylinder"],
            payload["horse_power"],
            payload["top_speed"],
            payload["seats"],
            payload["brand"],
            payload["country"],
            payload["mileage"],
            payload["service_cost"],
            payload["life_span"],
            payload["mileage_category"],
            payload["service_cost_category"],
            payload["life_span_category"],
            payload["price_category"],
            created_by,
        ),
    )


def import_cars_from_dataframe(df, created_by=None):
    df = df.copy()
    df.columns = normalize_csv_columns(df.columns)
    imported = 0
    skipped = 0

    conn = get_db_connection()
    for row in df.to_dict(orient="records"):
        payload = row_to_car_payload(row)
        if validate_car_payload(payload):
            skipped += 1
            continue
        insert_car(conn, payload, created_by=created_by)
        imported += 1

    conn.commit()
    conn.close()
    if imported:
        invalidate_data_cache()
    return imported, skipped


def seed_initial_cars():
    conn = get_db_connection()
    has_cars = conn.execute("SELECT id FROM cars LIMIT 1").fetchone()
    conn.close()
    if has_cars or not DEFAULT_CSV_PATH.exists():
        return

    df = pd.read_csv(DEFAULT_CSV_PATH)
    import_cars_from_dataframe(df)


def get_current_user():
    user_id = session.get("user_id")
    if not user_id:
        return None

    conn = get_db_connection()
    user = conn.execute(
        "SELECT id, username, email, role FROM users WHERE id = ?",
        (user_id,),
    ).fetchone()
    conn.close()
    return user


def login_required(view_func):
    @wraps(view_func)
    def wrapped_view(*args, **kwargs):
        if not get_current_user():
            flash("Please login to continue.", "error")
            return redirect(url_for("login"))
        return view_func(*args, **kwargs)

    return wrapped_view


def admin_required(view_func):
    @wraps(view_func)
    def wrapped_view(*args, **kwargs):
        user = get_current_user()
        if not user:
            flash("Please login to continue.", "error")
            return redirect(url_for("login"))
        if user["role"] != "admin":
            flash("Admin access is required for that page.", "error")
            return redirect(url_for("dashboard"))
        return view_func(*args, **kwargs)

    return wrapped_view


def fetch_cars():
    conn = get_db_connection()
    rows = conn.execute(
        """
        SELECT cars.*, users.username AS creator_name
        FROM cars
        LEFT JOIN users ON users.id = cars.created_by
        ORDER BY cars.created_at DESC, cars.id DESC
        """
    ).fetchall()
    conn.close()
    return rows


def fetch_car_by_id(car_id):
    conn = get_db_connection()
    car = conn.execute("SELECT * FROM cars WHERE id = ?", (car_id,)).fetchone()
    conn.close()
    return car


def fetch_cars_dataframe():
    if DATA_CACHE["cars_df"] is not None:
        return DATA_CACHE["cars_df"].copy()

    conn = get_db_connection()
    rows = conn.execute(
        """
        SELECT id, car_name, price, mileage, life_span, service_cost, brand, country
        FROM cars
        ORDER BY id DESC
        """
    ).fetchall()
    conn.close()

    if not rows:
        df = pd.DataFrame()
    else:
        df = pd.DataFrame([dict(row) for row in rows])

    DATA_CACHE["cars_df"] = df
    return df.copy()


def get_country_options():
    if DATA_CACHE["countries"] is not None:
        return list(DATA_CACHE["countries"])

    conn = get_db_connection()
    countries = conn.execute(
        "SELECT DISTINCT country FROM cars WHERE country IS NOT NULL AND country != '' ORDER BY country"
    ).fetchall()
    conn.close()
    DATA_CACHE["countries"] = [row["country"] for row in countries]
    return list(DATA_CACHE["countries"])


def get_brand_options():
    if DATA_CACHE["brands"] is not None:
        return list(DATA_CACHE["brands"])

    conn = get_db_connection()
    brands = conn.execute(
        "SELECT DISTINCT brand FROM cars WHERE brand IS NOT NULL AND brand != '' ORDER BY brand"
    ).fetchall()
    conn.close()
    DATA_CACHE["brands"] = [row["brand"] for row in brands]
    return list(DATA_CACHE["brands"])


def save_history(user_id, recommendation, filters):
    conn = get_db_connection()
    conn.execute(
        """
        INSERT INTO recommendation_history (
            user_id, recommended_car_id, recommended_car_name, selected_region, preferred_brand,
            max_price, min_mileage, min_life_span, max_service_cost
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            user_id,
            recommendation["id"],
            recommendation["car_name"],
            filters["region"],
            filters["brand"] or None,
            filters["price"],
            filters["mileage"],
            filters["lifespan"],
            filters["service_cost"],
        ),
    )
    conn.commit()
    conn.close()


def fetch_user_history(user_id):
    conn = get_db_connection()
    history = conn.execute(
        """
        SELECT *
        FROM recommendation_history
        WHERE user_id = ?
        ORDER BY created_at DESC, id DESC
        LIMIT 10
        """,
        (user_id,),
    ).fetchall()
    conn.close()
    return history


def fetch_all_user_history(user_id):
    conn = get_db_connection()
    history = conn.execute(
        """
        SELECT *
        FROM recommendation_history
        WHERE user_id = ?
        ORDER BY created_at DESC, id DESC
        """,
        (user_id,),
    ).fetchall()
    conn.close()
    return history


def fetch_booking_counts(user_id):
    conn = get_db_connection()
    rows = conn.execute(
        """
        SELECT status, COUNT(*) AS count
        FROM bookings
        WHERE user_id = ?
        GROUP BY status
        """,
        (user_id,),
    ).fetchall()
    conn.close()
    counts = {"pending": 0, "confirmed": 0, "completed": 0}
    for row in rows:
        if row["status"] in counts:
            counts[row["status"]] = row["count"]
    return counts


def fetch_user_bookings(user_id):
    conn = get_db_connection()
    rows = conn.execute(
        """
        SELECT *
        FROM bookings
        WHERE user_id = ?
        ORDER BY created_at DESC, id DESC
        """,
        (user_id,),
    ).fetchall()
    conn.close()
    return rows


def fetch_admin_bookings():
    conn = get_db_connection()
    rows = conn.execute(
        """
        SELECT bookings.*, users.username, users.email
        FROM bookings
        JOIN users ON users.id = bookings.user_id
        ORDER BY bookings.created_at DESC, bookings.id DESC
        """
    ).fetchall()
    conn.close()
    return rows


def build_pagination(current_page, total_pages):
    if total_pages <= 7:
        return list(range(1, total_pages + 1))

    pages = {1, total_pages, current_page}
    for offset in (-1, 1):
        neighbor = current_page + offset
        if 1 < neighbor < total_pages:
            pages.add(neighbor)

    if current_page <= 3:
        pages.update({2, 3, 4})
    if current_page >= total_pages - 2:
        pages.update({total_pages - 3, total_pages - 2, total_pages - 1})

    ordered_pages = sorted(page for page in pages if 1 <= page <= total_pages)
    display = []
    last_page = None
    for page in ordered_pages:
        if last_page is not None and page - last_page > 1:
            display.append(None)
        display.append(page)
        last_page = page
    return display


def paginate_admin_cars(page, per_page=20):
    if page < 1:
        page = 1

    conn = get_db_connection()
    total_cars = conn.execute("SELECT COUNT(*) AS count FROM cars").fetchone()["count"]
    total_pages = max(1, (total_cars + per_page - 1) // per_page)
    if page > total_pages:
        page = total_pages

    offset = (page - 1) * per_page
    cars = conn.execute(
        """
        SELECT cars.*, users.username AS creator_name
        FROM cars
        LEFT JOIN users ON users.id = cars.created_by
        ORDER BY cars.created_at DESC, cars.id DESC
        LIMIT ? OFFSET ?
        """,
        (per_page, offset),
    ).fetchall()
    conn.close()

    return {
        "cars": cars,
        "page": page,
        "per_page": per_page,
        "total_pages": total_pages,
        "page_numbers": build_pagination(page, total_pages),
        "total_cars": total_cars,
    }


def generate_pie_charts(df, region):
    region_key = normalize_lookup(region)
    if region_key in DATA_CACHE["charts"]:
        return DATA_CACHE["charts"][region_key]

    df_region = df[df["country"] == region_key]
    if df_region.empty:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    chart_pairs = [
        ("mileage", "Mileage Distribution", ["#ff9999", "#66b3ff"]),
        ("service_cost", "Service Cost Distribution", ["#ffcc99", "#99ff99"]),
        ("life_span", "Lifespan Distribution", ["#c2c2f0", "#ffb3e6"]),
    ]

    for axis, (column, title, colors) in zip(axes, chart_pairs):
        axis.pie(
            [df_region[column].mean(), df[column].mean()],
            labels=[region_key.upper(), "Global"],
            autopct="%1.1f%%",
            colors=colors,
        )
        axis.set_title(title)

    buf = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format="png")
    buf.seek(0)
    plt.close()
    chart_data = base64.b64encode(buf.getvalue()).decode("utf-8")
    DATA_CACHE["charts"][region_key] = chart_data
    return chart_data


def build_recommendation(filters):
    df = fetch_cars_dataframe()
    if df.empty:
        raise ValueError("No cars are available yet. Ask the admin to add or import car data.")

    required_columns = [
        "id",
        "car_name",
        "price",
        "mileage",
        "life_span",
        "service_cost",
        "brand",
        "country",
    ]
    df = df[required_columns].copy()

    for column in ["price", "mileage", "life_span", "service_cost"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df["brand"] = df["brand"].astype(str).str.lower().str.strip()
    df["country"] = df["country"].astype(str).str.lower().str.strip()
    df = df.dropna(subset=["price", "mileage", "life_span", "service_cost"])
    if df.empty:
        raise ValueError("Car data is incomplete, so recommendations cannot be generated.")

    brand_encoder = LabelEncoder()
    country_encoder = LabelEncoder()
    df["brand_encoded"] = brand_encoder.fit_transform(df["brand"])
    df["country_encoded"] = country_encoder.fit_transform(df["country"])

    region = normalize_lookup(filters["region"])
    if region not in country_encoder.classes_:
        raise ValueError("The selected region is not available in the current car database.")

    brand = normalize_lookup(filters["brand"])
    brand_encoded = -1
    brand_warning = None
    if brand:
        if brand in brand_encoder.classes_:
            brand_encoded = int(brand_encoder.transform([brand])[0])
        else:
            brand_warning = f'Brand "{filters["brand"]}" was not found, so the recommendation used all brands.'

    training_df = df.copy()
    training_df["brand_feature"] = training_df["brand_encoded"]
    if brand_encoded == -1:
        training_df["brand_feature"] = 0

    model_input = training_df[["price", "mileage", "life_span", "service_cost", "brand_feature", "country_encoded"]]
    model = DecisionTreeClassifier(random_state=42)
    model.fit(model_input, training_df["car_name"])

    input_brand = brand_encoded if brand_encoded != -1 else 0
    region_encoded = int(country_encoder.transform([region])[0])
    prediction_input = pd.DataFrame(
        [[
            filters["price"],
            filters["mileage"],
            filters["lifespan"],
            filters["service_cost"],
            input_brand,
            region_encoded,
        ]],
        columns=["price", "mileage", "life_span", "service_cost", "brand_feature", "country_encoded"],
    )
    recommended_name = model.predict(prediction_input)[0]

    recommended = df[df["car_name"] == recommended_name].iloc[0].to_dict()
    country_specific = None
    brand_specific = None

    if recommended["country"] != region:
        region_df = df[df["country"] == region].copy()
        if not region_df.empty:
            region_df["brand_feature"] = region_df["brand_encoded"]
            if brand_encoded == -1:
                region_df["brand_feature"] = 0
            region_model = DecisionTreeClassifier(random_state=42)
            region_model.fit(
                region_df[["price", "mileage", "life_span", "service_cost", "brand_feature", "country_encoded"]],
                region_df["car_name"],
            )
            country_name = region_model.predict(prediction_input)[0]
            country_specific = df[df["car_name"] == country_name].iloc[0].to_dict()

    if brand_encoded != -1:
        brand_df = df[df["brand"] == brand].copy()
        if not brand_df.empty:
            brand_df["brand_feature"] = brand_df["brand_encoded"]
            brand_model = DecisionTreeClassifier(random_state=42)
            brand_model.fit(
                brand_df[["price", "mileage", "life_span", "service_cost", "brand_feature", "country_encoded"]],
                brand_df["car_name"],
            )
            brand_name = brand_model.predict(prediction_input)[0]
            brand_specific = df[df["car_name"] == brand_name].iloc[0].to_dict()

    similar_cars = (
        df[df["brand"] == recommended["brand"]][["id", "car_name", "price", "country"]]
        .head(5)
        .to_dict(orient="records")
    )
    chart_url = generate_pie_charts(df, region)

    return {
        "recommended": recommended,
        "country_specific": country_specific,
        "brand_specific": brand_specific,
        "similar_cars": similar_cars,
        "pie_chart_url": chart_url,
        "brand_warning": brand_warning,
    }


@app.context_processor
def inject_current_user():
    return {"current_user": get_current_user(), "auth_page": False, "no_header": False}


@app.route("/")
def home():
    user = get_current_user()
    if not user:
        return render_template("landing.html")
    if user["role"] == "admin":
        return redirect(url_for("admin_dashboard"))
    return redirect(url_for("dashboard"))


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if get_current_user():
        return redirect(url_for("home"))

    if request.method == "POST":
        username = normalize_text(request.form.get("username"))
        email = normalize_lookup(request.form.get("email"))
        password = request.form.get("password", "")

        if not username or not email or not password:
            flash("Username, email, and password are required.", "error")
            return render_template("signup.html", auth_page=True)

        if len(password) < 6:
            flash("Password must be at least 6 characters long.", "error")
            return render_template("signup.html", auth_page=True)

        conn = get_db_connection()
        existing_user = conn.execute(
            "SELECT id FROM users WHERE lower(username) = lower(?) OR lower(email) = lower(?)",
            (username, email),
        ).fetchone()
        if existing_user:
            conn.close()
            flash("That username or email is already registered.", "error")
            return render_template("signup.html", auth_page=True)

        cursor = conn.execute(
            """
            INSERT INTO users (username, email, password_hash, role, created_at)
            VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
            """,
            (username, email, generate_password_hash(password), "user"),
        )
        conn.commit()
        session["user_id"] = cursor.lastrowid
        conn.close()
        flash("Account created successfully.", "success")
        return redirect(url_for("dashboard"))

    return render_template("signup.html", auth_page=True)


@app.route("/login", methods=["GET", "POST"])
def login():
    if get_current_user():
        return redirect(url_for("home"))

    if request.method == "POST":
        identifier = normalize_text(request.form.get("identifier"))
        password = request.form.get("password", "")

        if not identifier or not password:
            flash("Enter your email or username and password.", "error")
            return render_template("login.html", auth_page=True)

        conn = get_db_connection()
        user = conn.execute(
            """
            SELECT id, username, email, password_hash, role
            FROM users
            WHERE lower(username) = lower(?) OR lower(email) = lower(?)
            """,
            (identifier, identifier),
        ).fetchone()
        conn.close()

        if not user or not check_password_hash(user["password_hash"], password):
            flash("Invalid login credentials.", "error")
            return render_template("login.html", auth_page=True)

        session["user_id"] = user["id"]
        flash("Logged in successfully.", "success")
        return redirect(url_for("home"))

    return render_template("login.html", auth_page=True)


@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    flash("You have been logged out.", "success")
    return redirect(url_for("home"))


@app.route("/media/<path:filename>")
def media_file(filename):
    allowed_files = {"loading.gif", "404error.gif"}
    if filename not in allowed_files:
        abort(404)
    return send_from_directory(BASE_DIR, filename)


@app.route("/dashboard", methods=["GET", "POST"])
@login_required
def dashboard():
    user = get_current_user()
    if user["role"] == "admin":
        return redirect(url_for("admin_dashboard"))

    result = None
    brand_options = get_brand_options()
    country_options = get_country_options()

    if request.method == "POST":
        try:
            filters = {
                "price": float(request.form["price"]),
                "region": request.form["region"],
                "mileage": float(request.form["mileage"]),
                "lifespan": float(request.form["lifespan"]),
                "service_cost": float(request.form["service_cost"]),
                "brand": request.form.get("brand", ""),
            }
            result = build_recommendation(filters)
            save_history(user["id"], result["recommended"], filters)
            if result["brand_warning"]:
                flash(result["brand_warning"], "error")
        except Exception as exc:
            flash(str(exc), "error")

    booking_counts = fetch_booking_counts(user["id"])
    return render_template(
        "user_dashboard.html",
        brand_options=brand_options,
        country_options=country_options,
        result=result,
        booking_counts=booking_counts,
    )


@app.route("/history")
@login_required
def history_page():
    user = get_current_user()
    if user["role"] == "admin":
        return redirect(url_for("admin_dashboard"))

    history = fetch_all_user_history(user["id"])
    return render_template("history.html", history=history)


@app.route("/bookings")
@login_required
def bookings_page():
    user = get_current_user()
    if user["role"] == "admin":
        return redirect(url_for("admin_dashboard"))

    bookings = fetch_user_bookings(user["id"])
    counts = fetch_booking_counts(user["id"])
    return render_template("bookings.html", bookings=bookings, counts=counts)

def handle_booking_submission(user):
    car_name = normalize_text(request.form.get("car_name"))
    preferred_date = normalize_text(request.form.get("preferred_date"))
    preferred_time = normalize_text(request.form.get("preferred_time"))
    phone = normalize_text(request.form.get("phone"))
    location = normalize_text(request.form.get("location"))
    notes = normalize_text(request.form.get("notes"))

    if not all([car_name, preferred_date, preferred_time, phone, location]):
        flash("Please fill out all booking details.", "error")
        return False

    conn = get_db_connection()
    conn.execute(
        """
        INSERT INTO bookings (
            user_id, car_name, preferred_date, preferred_time,
            phone, location, notes, status, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', CURRENT_TIMESTAMP)
        """,
        (user["id"], car_name, preferred_date, preferred_time, phone, location, notes),
    )
    conn.commit()
    conn.close()
    flash("Test drive request submitted.", "success")
    return True


@app.route("/bookings/new", methods=["GET", "POST"])
@login_required
def new_booking():
    user = get_current_user()
    if user["role"] == "admin":
        return redirect(url_for("admin_dashboard"))

    if request.method == "POST":
        if handle_booking_submission(user):
            return redirect(url_for("bookings_page"))
        car_name = normalize_text(request.form.get("car_name"))
        return render_template("booking_form.html", car_name=car_name)

    car_name = normalize_text(request.args.get("car_name")) or "Selected Car"
    return render_template("booking_form.html", car_name=car_name)


@app.route("/bookings/create", methods=["POST"])
@login_required
def create_booking():
    user = get_current_user()
    if user["role"] == "admin":
        return redirect(url_for("admin_dashboard"))

    if handle_booking_submission(user):
        return redirect(url_for("bookings_page"))
    return redirect(url_for("dashboard"))


@app.route("/history/<int:history_id>/delete", methods=["POST"])
@login_required
def delete_history_item(history_id):
    user = get_current_user()
    conn = get_db_connection()
    conn.execute(
        "DELETE FROM recommendation_history WHERE id = ? AND user_id = ?",
        (history_id, user["id"]),
    )
    conn.commit()
    conn.close()
    flash("History item deleted.", "success")
    return redirect(url_for("history_page"))


@app.route("/history/clear", methods=["POST"])
@login_required
def clear_history():
    user = get_current_user()
    conn = get_db_connection()
    conn.execute("DELETE FROM recommendation_history WHERE user_id = ?", (user["id"],))
    conn.commit()
    conn.close()
    flash("All history cleared.", "success")
    return redirect(url_for("history_page"))


@app.route("/admin")
@admin_required
def admin_dashboard():
    conn = get_db_connection()
    counts = {
        "cars": conn.execute("SELECT COUNT(*) AS count FROM cars").fetchone()["count"],
        "users": conn.execute("SELECT COUNT(*) AS count FROM users WHERE role = 'user'").fetchone()["count"],
        "recommendations": conn.execute("SELECT COUNT(*) AS count FROM recommendation_history").fetchone()["count"],
        "bookings": conn.execute("SELECT COUNT(*) AS count FROM bookings").fetchone()["count"],
    }
    conn.close()
    return render_template(
        "admin_dashboard.html",
        counts=counts,
    )


@app.route("/admin/cars")
@admin_required
def admin_cars_page():
    page = request.args.get("page", 1, type=int)
    pagination = paginate_admin_cars(page)
    return render_template("admin_cars.html", **pagination)


@app.route("/admin/users")
@admin_required
def admin_users_page():
    conn = get_db_connection()
    users = conn.execute(
        """
        SELECT users.id, users.username, users.email, users.created_at,
               COUNT(recommendation_history.id) AS recommendation_count
        FROM users
        LEFT JOIN recommendation_history ON recommendation_history.user_id = users.id
        WHERE users.role = 'user'
        GROUP BY users.id, users.username, users.email, users.created_at
        ORDER BY users.created_at DESC, users.id DESC
        """
    ).fetchall()
    conn.close()
    return render_template("admin_users.html", users=users)


@app.route("/admin/users/<int:user_id>/delete", methods=["POST"])
@admin_required
def delete_user(user_id):
    conn = get_db_connection()
    user = conn.execute(
        "SELECT id, role FROM users WHERE id = ?",
        (user_id,),
    ).fetchone()

    if not user:
        conn.close()
        flash("User not found.", "error")
        return redirect(url_for("admin_users_page"))

    if user["role"] == "admin":
        conn.close()
        flash("Admin users cannot be deleted from here.", "error")
        return redirect(url_for("admin_users_page"))

    conn.execute("DELETE FROM recommendation_history WHERE user_id = ?", (user_id,))
    conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
    conn.commit()
    conn.close()
    flash("User deleted successfully.", "success")
    return redirect(url_for("admin_users_page"))


@app.route("/admin/recommendations")
@admin_required
def admin_recommendations_page():
    conn = get_db_connection()
    recommendation_rows = conn.execute(
        """
        SELECT recommendation_history.*, users.username, users.email
        FROM recommendation_history
        JOIN users ON users.id = recommendation_history.user_id
        ORDER BY recommendation_history.created_at DESC, recommendation_history.id DESC
        """
    ).fetchall()
    conn.close()
    return render_template("admin_recommendations.html", recommendation_rows=recommendation_rows)


@app.route("/admin/bookings")
@admin_required
def admin_bookings_page():
    rows = fetch_admin_bookings()
    counts = {"pending": 0, "confirmed": 0, "completed": 0}
    for row in rows:
        if row["status"] in counts:
            counts[row["status"]] += 1
    return render_template("admin_bookings.html", bookings=rows, counts=counts)


@app.route("/admin/bookings/<int:booking_id>/status", methods=["POST"])
@admin_required
def update_booking_status(booking_id):
    status = normalize_text(request.form.get("status"))
    if status not in {"pending", "confirmed", "completed"}:
        flash("Invalid booking status.", "error")
        return redirect(url_for("admin_bookings_page"))

    conn = get_db_connection()
    conn.execute(
        """
        UPDATE bookings
        SET status = ?, updated_at = CURRENT_TIMESTAMP
        WHERE id = ?
        """,
        (status, booking_id),
    )
    conn.commit()
    conn.close()
    flash("Booking updated.", "success")
    return redirect(url_for("admin_bookings_page"))


@app.route("/admin/tools")
@admin_required
def admin_tools_page():
    return render_template("admin_tools.html")


@app.route("/admin/cars/new", methods=["GET", "POST"])
@admin_required
def add_car():
    if request.method == "POST":
        payload = row_to_car_payload(request.form)
        payload["car_name"] = normalize_text(request.form.get("car_name"))
        payload["seats"] = normalize_text(request.form.get("seats"))
        missing_fields = validate_car_payload(payload)
        if missing_fields:
            flash(f"Missing required fields: {', '.join(missing_fields)}", "error")
            return render_template("car_form.html", form_title="Add Car", car=request.form)

        conn = get_db_connection()
        insert_car(conn, payload, created_by=get_current_user()["id"])
        conn.commit()
        conn.close()
        invalidate_data_cache()
        flash("Car added successfully.", "success")
        return redirect(url_for("admin_cars_page"))

    return render_template("car_form.html", form_title="Add Car", car=None)


@app.route("/admin/cars/<int:car_id>/edit", methods=["GET", "POST"])
@admin_required
def edit_car(car_id):
    car = fetch_car_by_id(car_id)
    if not car:
        flash("Car not found.", "error")
        return redirect(url_for("admin_dashboard"))

    if request.method == "POST":
        payload = row_to_car_payload(request.form)
        payload["car_name"] = normalize_text(request.form.get("car_name"))
        payload["seats"] = normalize_text(request.form.get("seats"))
        missing_fields = validate_car_payload(payload)
        if missing_fields:
            flash(f"Missing required fields: {', '.join(missing_fields)}", "error")
            return render_template("car_form.html", form_title="Edit Car", car=request.form)

        conn = get_db_connection()
        conn.execute(
            """
            UPDATE cars
            SET car_name = ?, price = ?, engine_capacity = ?, cylinder = ?, horse_power = ?,
                top_speed = ?, seats = ?, brand = ?, country = ?, mileage = ?, service_cost = ?,
                life_span = ?, mileage_category = ?, service_cost_category = ?, life_span_category = ?,
                price_category = ?, created_by = ?
            WHERE id = ?
            """,
            (
                payload["car_name"],
                payload["price"],
                payload["engine_capacity"],
                payload["cylinder"],
                payload["horse_power"],
                payload["top_speed"],
                payload["seats"],
                payload["brand"],
                payload["country"],
                payload["mileage"],
                payload["service_cost"],
                payload["life_span"],
                payload["mileage_category"],
                payload["service_cost_category"],
                payload["life_span_category"],
                payload["price_category"],
                get_current_user()["id"],
                car_id,
            ),
        )
        conn.commit()
        conn.close()
        invalidate_data_cache()
        flash("Car updated successfully.", "success")
        return redirect(url_for("admin_cars_page"))

    return render_template("car_form.html", form_title="Edit Car", car=car)


@app.route("/admin/cars/<int:car_id>/delete", methods=["POST"])
@admin_required
def delete_car(car_id):
    conn = get_db_connection()
    conn.execute("DELETE FROM cars WHERE id = ?", (car_id,))
    conn.commit()
    conn.close()
    invalidate_data_cache()
    flash("Car deleted successfully.", "success")
    return redirect(url_for("admin_cars_page"))


@app.route("/admin/cars/clear", methods=["POST"])
@admin_required
def clear_all_cars():
    conn = get_db_connection()
    conn.execute("DELETE FROM cars")
    conn.commit()
    conn.close()
    invalidate_data_cache()
    flash("All cars deleted successfully.", "success")
    return redirect(url_for("admin_cars_page"))


@app.route("/admin/cars/upload", methods=["POST"])
@admin_required
def upload_cars():
    csv_file = request.files.get("csv_file")
    if not csv_file or not csv_file.filename:
        flash("Choose a CSV file to upload.", "error")
        return redirect(url_for("admin_dashboard"))

    try:
        df = pd.read_csv(csv_file)
        imported, skipped = import_cars_from_dataframe(df, created_by=get_current_user()["id"])
        flash(f"CSV import complete. Added {imported} cars and skipped {skipped} invalid rows.", "success")
    except Exception as exc:
        flash(f"CSV upload failed: {exc}", "error")
    return redirect(url_for("admin_dashboard"))


@app.errorhandler(404)
def page_not_found(error):
    return render_template("404.html", auth_page=True, no_header=True), 404


init_db()
create_default_admin()
seed_initial_cars()


if __name__ == "__main__":
    app.run(debug=True)
