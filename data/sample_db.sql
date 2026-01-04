CREATE TABLE employees (
    id SERIAL PRIMARY KEY,
    name VARCHAR(100),
    department VARCHAR(50),
    salary INT,
    join_date DATE
);

INSERT INTO employees (name, department, salary, join_date) VALUES
('Alice', 'Engineering', 120000, '2023-01-15'),
('Bob', 'Sales', 90000, '2023-06-20'),
('Carol', 'HR', 80000, '2024-02-10'),
('David', 'Engineering', 135000, '2022-11-01');

CREATE TABLE inventory (
    id SERIAL PRIMARY KEY,
    product_name VARCHAR(100),
    stock INT,
    price DECIMAL
);

INSERT INTO inventory (product_name, stock, price) VALUES
('Laptop Pro', 45, 1499.99),
('Wireless Mouse', 120, 39.99),
('USB-C Hub', 80, 69.99);