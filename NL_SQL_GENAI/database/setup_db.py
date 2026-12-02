from database.db import get_connection


def setup_database(db_path=None):
    """Initialize the local SQLite demo database with employees, customers, products, and orders."""
    connection = get_connection(db_path)
    cursor = connection.cursor()
    cursor.execute("PRAGMA foreign_keys = ON")

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS employees (
            employee_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            age INTEGER,
            department TEXT,
            salary REAL,
            city TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS customers (
            customer_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            age INTEGER,
            city TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS products (
            product_id INTEGER PRIMARY KEY,
            product_name TEXT NOT NULL,
            category TEXT NOT NULL,
            price REAL NOT NULL,
            sales REAL NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS orders (
            order_id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL,
            product_id INTEGER NOT NULL,
            quantity INTEGER NOT NULL,
            amount REAL NOT NULL,
            order_date TEXT NOT NULL,
            FOREIGN KEY (customer_id) REFERENCES customers(customer_id),
            FOREIGN KEY (product_id) REFERENCES products(product_id)
        )
    """)

    employees = [
        (101, "Arun", 25, "IT", 60000, "Chennai"),
        (102, "Priya", 28, "HR", 45000, "Bangalore"),
        (103, "Kumar", 30, "IT", 75000, "Chennai"),
        (104, "Divya", 24, "Finance", 35000, "Hyderabad"),
        (105, "Rahul", 32, "IT", 80000, "Mumbai"),
        (106, "Sneha", 29, "Marketing", 52000, "Bangalore"),
        (107, "Vikram", 35, "Finance", 90000, "Delhi"),
    ]

    customers = [
        (1, "Ravi", 25, "Chennai"),
        (2, "Anu", 30, "Bangalore"),
        (3, "Karthik", 22, "Chennai"),
        (4, "Meena", 35, "Mumbai"),
        (5, "Suresh", 28, "Hyderabad"),
    ]

    products = [
        (1, "Laptop", "Electronics", 65000.0, 15500.0),
        (2, "Phone", "Electronics", 32000.0, 11900.0),
        (3, "Headphones", "Audio", 4500.0, 6400.0),
        (4, "Monitor", "Electronics", 18000.0, 5900.0),
        (5, "Keyboard", "Accessories", 2500.0, 4200.0),
        (6, "Mouse", "Accessories", 1200.0, 1800.0),
    ]

    orders = [
        (1001, 1, 1, 1, 65000.0, "2026-10-01"),
        (1002, 2, 2, 2, 64000.0, "2026-10-03"),
        (1003, 1, 3, 2, 9000.0, "2026-10-05"),
        (1004, 3, 5, 3, 7500.0, "2026-10-08"),
        (1005, 4, 4, 1, 18000.0, "2026-10-12"),
        (1006, 5, 1, 1, 65000.0, "2026-10-15"),
        (1007, 2, 6, 4, 4800.0, "2026-10-19"),
    ]

    cursor.executemany(
        "INSERT OR REPLACE INTO employees VALUES (?, ?, ?, ?, ?, ?)",
        employees,
    )
    cursor.executemany(
        "INSERT OR REPLACE INTO customers VALUES (?, ?, ?, ?)",
        customers,
    )
    cursor.executemany(
        "INSERT OR REPLACE INTO products VALUES (?, ?, ?, ?, ?)",
        products,
    )
    cursor.executemany(
        "INSERT OR REPLACE INTO orders VALUES (?, ?, ?, ?, ?, ?)",
        orders,
    )

    connection.commit()
    connection.close()
    print("Database created successfully!")


if __name__ == "__main__":
    setup_database()
