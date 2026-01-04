# create_db.py — run this ONCE
import sqlite3

conn = sqlite3.connect("data/company.db")
c = conn.cursor()

# Employees table
c.execute('''
CREATE TABLE employees (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    department TEXT,
    salary INTEGER,
    join_date TEXT
)
''')

c.executemany('''
INSERT INTO employees (name, department, salary, join_date) VALUES (?, ?, ?, ?)
''', [
    ('Alice', 'Engineering', 120000, '2023-01-15'),
    ('Bob', 'Sales', 90000, '2023-06-20'),
    ('Carol', 'HR', 80000, '2024-02-10'),
    ('David', 'Engineering', 135000, '2022-11-01')
])

# Inventory table
c.execute('''
CREATE TABLE inventory (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    product_name TEXT,
    stock INTEGER,
    price REAL
)
''')

c.executemany('''
INSERT INTO inventory (product_name, stock, price) VALUES (?, ?, ?)
''', [
    ('Laptop Pro', 45, 1499.99),
    ('Wireless Mouse', 120, 39.99),
    ('USB-C Hub', 80, 69.99)
])

conn.commit()
conn.close()
print("SQLite database created at data/company.db")