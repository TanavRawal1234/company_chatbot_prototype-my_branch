import sqlite3
import random
from datetime import datetime, timedelta

# Set seed for reproducibility
random.seed(42)

# Connect to SQLite database (creates 'sales_data.db' if it doesn't exist)
conn = sqlite3.connect('sales_data.db')
cur = conn.cursor()

# Create the sales table
cur.execute('''
CREATE TABLE IF NOT EXISTS sales (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,
    product_category TEXT NOT NULL,
    units_sold INTEGER NOT NULL,
    unit_price REAL NOT NULL,
    revenue REAL NOT NULL,
    cost_per_unit REAL NOT NULL,
    total_cost REAL NOT NULL,
    profit REAL NOT NULL,
    region TEXT NOT NULL,
    promotion INTEGER NOT NULL  -- 1 for True, 0 for False (using INTEGER for BOOLEAN compatibility)
)
''')

# Define categories and regions
categories = ['Electronics', 'Clothing', 'Home & Garden', 'Sports', 'Books']
regions = ['North', 'South', 'East', 'West']

# Generate data for ~2.5 years (from Jan 1, 2023)
start_date = datetime(2023, 1, 1)
num_days = 365 * 2 + 180  # 912 days total
data = []

for i in range(num_days):
    current_date = start_date + timedelta(days=i)
    date_str = current_date.strftime('%Y-%m-%d')
    
    # Seasonal multiplier (higher in Q4, extra boost in November for holidays)
    month = current_date.month
    seasonal_multiplier = 1.5 if month in [10, 11, 12] else 1.0
    if month == 11:
        seasonal_multiplier = 2.0
    
    for category in categories:
        for region in regions:
            # Base units sold per category
            base_units = {
                'Electronics': 50,
                'Clothing': 100,
                'Home & Garden': 80,
                'Sports': 70,
                'Books': 120
            }[category]
            
            # Region sales variation
            region_factor = {'North': 1.1, 'South': 0.9, 'East': 1.0, 'West': 1.2}.get(region, 1.0)
            
            # Promotion (20% chance, significantly boosts sales)
            promotion = 1 if random.random() < 0.2 else 0
            promo_factor = 1.8 if promotion else 1.0
            
            # Random daily variation
            variation = random.uniform(0.7, 1.3)
            
            units_sold = int(base_units * seasonal_multiplier * region_factor * promo_factor * variation)
            units_sold = max(10, units_sold)  # Ensure minimum sales
            
            # Unit price ranges per category
            unit_price = {
                'Electronics': random.uniform(100, 500),
                'Clothing': random.uniform(20, 100),
                'Home & Garden': random.uniform(30, 150),
                'Sports': random.uniform(50, 200),
                'Books': random.uniform(10, 50)
            }[category]
            
            # Cost is 50-80% of price (20-50% profit margin)
            cost_per_unit = unit_price * random.uniform(0.5, 0.8)
            
            revenue = units_sold * unit_price
            total_cost = units_sold * cost_per_unit
            profit = revenue - total_cost
            
            data.append((
                date_str,
                category,
                units_sold,
                round(unit_price, 2),
                round(revenue, 2),
                round(cost_per_unit, 2),
                round(total_cost, 2),
                round(profit, 2),
                region,
                promotion
            ))

# Insert all data
cur.executemany('''
INSERT INTO sales 
(date, product_category, units_sold, unit_price, revenue, cost_per_unit, total_cost, profit, region, promotion)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
''', data)

conn.commit()
conn.close()

print("Database 'sales_data.db' created successfully with 18,200 records.")
print("This dataset includes clear relationships for analysis:")
print("- Strong positive correlation between units_sold and revenue/profit")
print("- Higher sales during holidays/Q4 (seasonality)")
print("- Promotion significantly boosts units_sold and profit")
print("- Regional and category differences")
print("- Profit directly derived from revenue minus costs")