import json
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

TRAIN_DOMAINS = [
    {
        "schema": {
            "employees": ["employee_id", "name", "age", "department", "salary", "city"],
            "departments": ["department_id", "department_name", "budget", "location"],
        },
        "primary": "employees",
        "singular": "employee",
        "id_col": "employee_id",
        "name_col": "name",
        "cat_col": "department",
        "loc_col": "city",
        "num1": "salary",
        "num2": "age",
        "strings": {
            "name": ["Arun", "Priya", "Kumar", "Divya", "Rahul", "Sneha"],
            "department": ["IT", "HR", "Finance", "Marketing", "Sales"],
            "city": ["Chennai", "Bangalore", "Mumbai", "Hyderabad", "Delhi"],
        },
        "nums": {"salary": [30000, 40000, 50000, 65000, 80000], "age": [22, 25, 30, 35, 40], "employee_id": [101, 102, 103, 104, 105]},
        "join": {
            "left": "employees",
            "right": "departments",
            "on_left": "department",
            "on_right": "department_name",
            "left_col": "name",
            "right_col": "budget",
        },
    },
    {
        "schema": {
            "customers": ["customer_id", "name", "age", "city"],
            "orders": ["order_id", "customer_id", "product_id", "quantity", "amount", "status"],
            "products": ["product_id", "product_name", "category", "price", "sales"],
        },
        "primary": "products",
        "singular": "product",
        "id_col": "product_id",
        "name_col": "product_name",
        "cat_col": "category",
        "loc_col": None,
        "num1": "sales",
        "num2": "price",
        "strings": {
            "product_name": ["Laptop", "Phone", "Monitor", "Keyboard", "Headphones", "Mouse"],
            "category": ["Electronics", "Audio", "Accessories", "Office"],
        },
        "nums": {"sales": [2000, 5000, 10000, 15000], "price": [1200, 4500, 18000, 32000, 65000], "product_id": [1, 2, 3, 4, 5]},
        "join": {
            "left": "orders",
            "right": "customers",
            "on_left": "customer_id",
            "on_right": "customer_id",
            "left_col": "amount",
            "right_col": "name",
        },
    },
    {
        "schema": {
            "customers": ["customer_id", "name", "age", "city"],
            "orders": ["order_id", "customer_id", "product_id", "quantity", "amount", "status"],
        },
        "primary": "orders",
        "singular": "order",
        "id_col": "order_id",
        "name_col": "status",
        "cat_col": "status",
        "loc_col": None,
        "num1": "amount",
        "num2": "quantity",
        "strings": {
            "status": ["Pending", "Shipped", "Delivered", "Cancelled"],
        },
        "nums": {"amount": [500, 1500, 5000, 20000, 50000], "quantity": [1, 2, 3, 5, 10], "order_id": [1001, 1002, 1003, 1004]},
        "join": {
            "left": "orders",
            "right": "customers",
            "on_left": "customer_id",
            "on_right": "customer_id",
            "left_col": "amount",
            "right_col": "city",
        },
    },
    {
        "schema": {
            "students": ["student_id", "name", "age", "grade", "score", "city"],
        },
        "primary": "students",
        "singular": "student",
        "id_col": "student_id",
        "name_col": "name",
        "cat_col": "grade",
        "loc_col": "city",
        "num1": "score",
        "num2": "age",
        "strings": {
            "name": ["Aarav", "Diya", "Kabir", "Meera", "Rohan"],
            "grade": ["A", "B", "C"],
            "city": ["Chennai", "Pune", "Delhi", "Kolkata"],
        },
        "nums": {"score": [60, 75, 85, 90, 95], "age": [18, 19, 20, 21, 22], "student_id": [1, 2, 3, 4, 5]},
    },
    {
        "schema": {
            "invoices": ["invoice_id", "vendor", "category", "total_amount", "tax", "status"],
        },
        "primary": "invoices",
        "singular": "invoice",
        "id_col": "invoice_id",
        "name_col": "vendor",
        "cat_col": "category",
        "loc_col": None,
        "num1": "total_amount",
        "num2": "tax",
        "strings": {
            "vendor": ["Acme", "Globex", "Initech", "Umbrella"],
            "category": ["Cloud", "Hardware", "Consulting", "Travel"],
            "status": ["Paid", "Unpaid", "Overdue"],
        },
        "nums": {"total_amount": [1000, 2500, 10000, 25000], "tax": [100, 250, 500, 1200], "invoice_id": [201, 202, 203, 204]},
    },
    {
        "schema": {
            "books": ["book_id", "title", "author", "genre", "price", "pages"],
        },
        "primary": "books",
        "singular": "book",
        "id_col": "book_id",
        "name_col": "title",
        "cat_col": "genre",
        "loc_col": None,
        "num1": "price",
        "num2": "pages",
        "strings": {
            "title": ["Dune", "Foundation", "Clean Code", "Sapiens"],
            "genre": ["SciFi", "Tech", "History", "Fiction"],
        },
        "nums": {"price": [300, 500, 800, 1200], "pages": [200, 350, 500, 750], "book_id": [11, 12, 13, 14]},
    },
]

# Held-out unseen schemas for honest generalization evaluation
VAL_DOMAINS = [
    {
        "schema": {
            "patients": ["patient_id", "name", "age", "ward", "bill_amount", "city"],
            "admissions": ["admission_id", "patient_id", "doctor", "days", "charge"],
        },
        "primary": "patients",
        "singular": "patient",
        "id_col": "patient_id",
        "name_col": "name",
        "cat_col": "ward",
        "loc_col": "city",
        "num1": "bill_amount",
        "num2": "age",
        "strings": {
            "name": ["Ananya", "Karthik", "Neha", "Suresh"],
            "ward": ["ICU", "General", "Cardiology", "Ortho"],
            "city": ["Chennai", "Mumbai", "Jaipur", "Kochi"],
        },
        "nums": {"bill_amount": [5000, 15000, 40000, 75000], "age": [25, 45, 60, 70], "patient_id": [501, 502, 503, 504]},
        "join": {
            "left": "admissions",
            "right": "patients",
            "on_left": "patient_id",
            "on_right": "patient_id",
            "left_col": "charge",
            "right_col": "name",
        },
    },
    {
        "schema": {
            "vehicles": ["vehicle_id", "model", "fuel_type", "mileage", "price", "city"],
        },
        "primary": "vehicles",
        "singular": "vehicle",
        "id_col": "vehicle_id",
        "name_col": "model",
        "cat_col": "fuel_type",
        "loc_col": "city",
        "num1": "price",
        "num2": "mileage",
        "strings": {
            "model": ["Civic", "Corolla", "Model3", "Swift"],
            "fuel_type": ["Petrol", "Diesel", "Electric", "Hybrid"],
            "city": ["Pune", "Delhi", "Bangalore", "Surat"],
        },
        "nums": {"price": [600000, 1200000, 2500000, 4000000], "mileage": [15, 20, 25, 30], "vehicle_id": [71, 72, 73, 74]},
    },
    {
        "schema": {
            "employees": ["employee_id", "name", "age", "department", "salary", "city"],
            "customers": ["customer_id", "name", "age", "city"],
        },
        "primary": "employees",
        "singular": "employee",
        "id_col": "employee_id",
        "name_col": "name",
        "cat_col": "department",
        "loc_col": "city",
        "num1": "salary",
        "num2": "age",
        "strings": {
            "name": ["Vikram", "Lakshmi", "Ramesh"],
            "department": ["IT", "Finance", "Operations"],
            "city": ["Chennai", "Delhi", "Pune"],
        },
        "nums": {"salary": [45000, 55000, 70000], "age": [27, 33, 38], "employee_id": [108, 109, 110]},
    },
]

CUSTOM_TRAINING_EXAMPLES = [
    {
        "category": "filter",
        "schema": {
            "customers": ["customer_id", "name", "age", "city"],
            "employees": ["employee_id", "name", "age", "department", "salary", "city"],
            "orders": ["order_id", "customer_id", "product_id", "quantity", "amount", "order_date"],
            "products": ["product_id", "product_name", "category", "price", "sales"],
        },
        "question": "give the employees whose salary exceeds 750",
        "sql": "SELECT * FROM `employees` WHERE `salary` > 750",
    },
]

POSITIONAL_INSERT_SCHEMA = {
    "students": ["student_id", "name", "age", "gender"],
}
_POSITIONAL_INSERT_ROWS = [
    (5, "Evangeline", 25, "female"),
    (6, "David", 50, "male"),
    (7, "Charlie", 30, "male"),
    (8, "Alice", 22, "female"),
]
_POSITIONAL_INSERT_PROMPTS = (
    "insert into students table of values {id},{name},{age},{gender}",
    "insert into students table of values ({id},'{name}',{age},'{gender}')",
    "add a row to students with values {id}, {name}, {age}, {gender}",
    "insert a student into students using values ({id}, {name}, {age}, {gender})",
)
POSITIONAL_INSERT_TRAINING_EXAMPLES = [
    {
        "category": "insert",
        "schema": POSITIONAL_INSERT_SCHEMA,
        "question": prompt.format(
            id=student_id,
            name=name,
            age=age,
            gender=gender,
        ),
        "sql": (
            "INSERT INTO `students` (`student_id`, `name`, `age`, `gender`) "
            f"VALUES ({student_id}, '{name}', {age}, '{gender}')"
        ),
    }
    for student_id, name, age, gender in _POSITIONAL_INSERT_ROWS
    for prompt in _POSITIONAL_INSERT_PROMPTS
]

EMPLOYEE_PROMPT_SCHEMA = {
    "employees": ["employee_id", "name", "age", "department", "salary", "city"],
}

TARGETED_EMPLOYEE_EXAMPLES = [
    {
        "category": "filter",
        "schema": EMPLOYEE_PROMPT_SCHEMA,
        "question": "Show employees with a salary greater than 60000",
        "sql": "SELECT * FROM `employees` WHERE `salary` > 60000",
    },
    {
        "category": "filter",
        "schema": EMPLOYEE_PROMPT_SCHEMA,
        "question": "Find all employees in the Engineering department",
        "sql": "SELECT * FROM `employees` WHERE `department` = 'Engineering'",
    },
    {
        "category": "filter",
        "schema": EMPLOYEE_PROMPT_SCHEMA,
        "question": "List names and salaries of employees earning between 45000 and 80000",
        "sql": "SELECT `name`, `salary` FROM `employees` WHERE `salary` BETWEEN 45000 AND 80000",
    },
    {
        "category": "filter",
        "schema": EMPLOYEE_PROMPT_SCHEMA,
        "question": "Show employees whose name starts with A",
        "sql": "SELECT * FROM `employees` WHERE `name` LIKE 'A%'",
    },
    {
        "category": "order_limit",
        "schema": EMPLOYEE_PROMPT_SCHEMA,
        "question": "Show the top 5 highest-paid employees",
        "sql": "SELECT * FROM `employees` ORDER BY `salary` DESC LIMIT 5",
    },
    {
        "category": "order_limit",
        "schema": EMPLOYEE_PROMPT_SCHEMA,
        "question": "List all employees ordered by salary from lowest to highest",
        "sql": "SELECT * FROM `employees` ORDER BY `salary` ASC",
    },
    {
        "category": "order_limit",
        "schema": EMPLOYEE_PROMPT_SCHEMA,
        "question": "Sort employees alphabetically by name",
        "sql": "SELECT * FROM `employees` ORDER BY `name` ASC",
    },
    {
        "category": "aggregate",
        "schema": EMPLOYEE_PROMPT_SCHEMA,
        "question": "What is the average salary of all employees?",
        "sql": "SELECT AVG(`salary`) AS average_salary FROM `employees`",
    },
    {
        "category": "group_by",
        "schema": EMPLOYEE_PROMPT_SCHEMA,
        "question": "Find the total salary payout for each department",
        "sql": "SELECT `department`, SUM(`salary`) AS total_salary FROM `employees` GROUP BY `department`",
    },
    {
        "category": "group_by",
        "schema": EMPLOYEE_PROMPT_SCHEMA,
        "question": "Count how many employees work in each department",
        "sql": "SELECT `department`, COUNT(*) AS employee_count FROM `employees` GROUP BY `department`",
    },
    {
        "category": "order_limit",
        "schema": EMPLOYEE_PROMPT_SCHEMA,
        "question": "Which department has the highest maximum salary?",
        "sql": "SELECT `department`, MAX(`salary`) AS max_salary FROM `employees` GROUP BY `department` ORDER BY max_salary DESC LIMIT 1",
    },
    {
        "category": "group_by",
        "schema": EMPLOYEE_PROMPT_SCHEMA,
        "question": "Show departments that have more than 3 employees",
        "sql": "SELECT `department`, COUNT(*) AS employee_count FROM `employees` GROUP BY `department` HAVING COUNT(*) > 3",
    },
    {
        "category": "distinct",
        "schema": EMPLOYEE_PROMPT_SCHEMA,
        "question": "List all unique departments",
        "sql": "SELECT DISTINCT `department` FROM `employees`",
    },
    {
        "category": "filter",
        "schema": EMPLOYEE_PROMPT_SCHEMA,
        "question": "Find the salary and department of the employee with id 5",
        "sql": "SELECT `salary`, `department` FROM `employees` WHERE `employee_id` = 5",
    },
]

WORKBENCH_EMPLOYEE_SCHEMA = {
    "employees": ["id", "name", "department", "salary"],
}

WORKBENCH_EMPLOYEE_EXAMPLES = [
    {
        "category": "select_all",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Show all employees",
        "sql": "SELECT * FROM `employees`",
    },
    {
        "category": "select_cols",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "List all employee names and their departments",
        "sql": "SELECT `name`, `department` FROM `employees`",
    },
    {
        "category": "filter",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Get the salary of Sam",
        "sql": "SELECT `salary` FROM `employees` WHERE `name` = 'Sam'",
    },
    {
        "category": "filter",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Find employee details for id 7",
        "sql": "SELECT * FROM `employees` WHERE `id` = 7",
    },
    {
        "category": "filter",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Show employees with salary greater than 4000",
        "sql": "SELECT * FROM `employees` WHERE `salary` > 4000",
    },
    {
        "category": "filter_compound",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Find employees in the ece department earning at least 4000",
        "sql": "SELECT * FROM `employees` WHERE `department` = 'ece' AND `salary` >= 4000",
    },
    {
        "category": "filter",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "List employees in either arts or ece department",
        "sql": "SELECT * FROM `employees` WHERE `department` IN ('arts', 'ece')",
    },
    {
        "category": "filter",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Show employees with salary between 750 and 5000",
        "sql": "SELECT * FROM `employees` WHERE `salary` BETWEEN 750 AND 5000",
    },
    {
        "category": "filter",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Find employees whose name starts with m",
        "sql": "SELECT * FROM `employees` WHERE `name` LIKE 'm%'",
    },
    {
        "category": "filter",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Show employees with zero salary",
        "sql": "SELECT * FROM `employees` WHERE `salary` = 0",
    },
    {
        "category": "order_limit",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Show the highest paid employee",
        "sql": "SELECT * FROM `employees` ORDER BY `salary` DESC LIMIT 1",
    },
    {
        "category": "order_limit",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "List top 2 lowest paid employees",
        "sql": "SELECT * FROM `employees` ORDER BY `salary` ASC LIMIT 2",
    },
    {
        "category": "order_limit",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Sort all employees alphabetically by name",
        "sql": "SELECT * FROM `employees` ORDER BY `name` ASC",
    },
    {
        "category": "aggregate",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Count total number of employees",
        "sql": "SELECT COUNT(*) FROM `employees`",
    },
    {
        "category": "aggregate",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "What is the total salary of all employees?",
        "sql": "SELECT SUM(`salary`) FROM `employees`",
    },
    {
        "category": "aggregate",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Find the average salary in the arts department",
        "sql": "SELECT AVG(`salary`) FROM `employees` WHERE `department` = 'arts'",
    },
    {
        "category": "group_by",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Show the number of employees in each department",
        "sql": "SELECT `department`, COUNT(*) FROM `employees` GROUP BY `department`",
    },
    {
        "category": "group_by",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Find total salary per department",
        "sql": "SELECT `department`, SUM(`salary`) FROM `employees` GROUP BY `department`",
    },
    {
        "category": "group_by",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "List departments where average salary is above 3000",
        "sql": "SELECT `department`, AVG(`salary`) FROM `employees` GROUP BY `department` HAVING AVG(`salary`) > 3000",
    },
    {
        "category": "distinct",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "List all unique departments",
        "sql": "SELECT DISTINCT `department` FROM `employees`",
    },
    {
        "category": "filter",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Find employees earning more than the average salary",
        "sql": "SELECT * FROM `employees` WHERE `salary` > (SELECT AVG(`salary`) FROM `employees`)",
    },
    {
        "category": "aggregate",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Find the second highest salary",
        "sql": "SELECT MAX(`salary`) FROM `employees` WHERE `salary` < (SELECT MAX(`salary`) FROM `employees`)",
    },
    {
        "category": "insert",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Add a new employee with id 8, name Arun, department cse, and salary 30000",
        "sql": "INSERT INTO `employees` (`id`, `name`, `department`, `salary`) VALUES (8, 'Arun', 'cse', 30000)",
    },
    {
        "category": "insert",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Insert employee Ravi with id 9 in mech department earning 25000",
        "sql": "INSERT INTO `employees` (`id`, `name`, `department`, `salary`) VALUES (9, 'Ravi', 'mech', 25000)",
    },
    {
        "category": "insert",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Add a new employee named Priya with id 10 in the it department",
        "sql": "INSERT INTO `employees` (`id`, `name`, `department`) VALUES (10, 'Priya', 'it')",
    },
    {
        "category": "insert",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Insert two employees: id 11 Karthik in ece with salary 15000, and id 12 Divya in arts with salary 20000",
        "sql": "INSERT INTO `employees` (`id`, `name`, `department`, `salary`) VALUES (11, 'Karthik', 'ece', 15000), (12, 'Divya', 'arts', 20000)",
    },
    {
        "category": "update",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Update Sam's salary to 50000",
        "sql": "UPDATE `employees` SET `salary` = 50000 WHERE `name` = 'Sam'",
    },
    {
        "category": "update",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Change the department of employee with id 5 to cse",
        "sql": "UPDATE `employees` SET `department` = 'cse' WHERE `id` = 5",
    },
    {
        "category": "update",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Rename employee mental to Vikram",
        "sql": "UPDATE `employees` SET `name` = 'Vikram' WHERE `name` = 'mental'",
    },
    {
        "category": "update",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Increase bose's salary by 1000",
        "sql": "UPDATE `employees` SET `salary` = `salary` + 1000 WHERE `name` = 'bose'",
    },
    {
        "category": "update",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Give a 10 percent salary hike to everyone in the ece department",
        "sql": "UPDATE `employees` SET `salary` = `salary` * 1.10 WHERE `department` = 'ece'",
    },
    {
        "category": "update",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Reduce salary by 500 for employees earning more than 40000",
        "sql": "UPDATE `employees` SET `salary` = `salary` - 500 WHERE `salary` > 40000",
    },
    {
        "category": "update",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Update masa's department to it and set salary to 12000",
        "sql": "UPDATE `employees` SET `department` = 'it', `salary` = 12000 WHERE `name` = 'masa'",
    },
    {
        "category": "update",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Set salary to 1000 for all employees who currently have 0 salary",
        "sql": "UPDATE `employees` SET `salary` = 1000 WHERE `salary` = 0",
    },
    {
        "category": "delete",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Delete the employee with id 1",
        "sql": "DELETE FROM `employees` WHERE `id` = 1",
    },
    {
        "category": "delete",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Remove employee named masa",
        "sql": "DELETE FROM `employees` WHERE `name` = 'masa'",
    },
    {
        "category": "delete",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Delete all employees in the dubakur department",
        "sql": "DELETE FROM `employees` WHERE `department` = 'dubakur'",
    },
    {
        "category": "delete",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Remove all employees earning less than 1000",
        "sql": "DELETE FROM `employees` WHERE `salary` < 1000",
    },
    {
        "category": "delete",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Delete all records from the employees table",
        "sql": "DELETE FROM `employees`",
    },
    {
        "category": "delete",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Truncate the employees table",
        "sql": "TRUNCATE TABLE `employees`",
    },
    {
        "category": "ddl",
        "schema": {},
        "dialect": "mysql",
        "question": "Create the employees table with id as primary key, name, department, and salary",
        "sql": "CREATE TABLE `employees` (`id` INT PRIMARY KEY, `name` VARCHAR(100), `department` VARCHAR(100), `salary` DECIMAL(10, 2))",
    },
    {
        "category": "ddl",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Add an email column to the employees table",
        "sql": "ALTER TABLE `employees` ADD COLUMN `email` VARCHAR(150)",
    },
    {
        "category": "ddl",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Add an age integer column to employees",
        "sql": "ALTER TABLE `employees` ADD COLUMN `age` INT",
    },
    {
        "category": "ddl",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Remove the department column from employees",
        "sql": "ALTER TABLE `employees` DROP COLUMN `department`",
    },
    {
        "category": "ddl",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Modify salary column in employees to integer",
        "sql": "ALTER TABLE `employees` MODIFY COLUMN `salary` INT",
    },
    {
        "category": "ddl",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Rename column name to employee_name in employees table",
        "sql": "ALTER TABLE `employees` RENAME COLUMN `name` TO `employee_name`",
    },
    {
        "category": "ddl",
        "schema": WORKBENCH_EMPLOYEE_SCHEMA,
        "dialect": "mysql",
        "question": "Drop the employees table",
        "sql": "DROP TABLE `employees`",
    },
]


def _build_examples_for_domain(domain, rng):
    schema = domain["schema"]
    t = domain["primary"]
    s = domain["singular"]
    id_col = domain["id_col"]
    name_col = domain["name_col"]
    cat_col = domain["cat_col"]
    loc_col = domain["loc_col"]
    n1 = domain["num1"]
    n2 = domain["num2"]

    samples = []

    def add(category, question, sql):
        samples.append({
            "category": category,
            "schema": schema,
            "question": question,
            "sql": sql,
        })

    def add_variants(category, questions, sql):
        for question in questions:
            add(category, question, sql)

    # 1. SELECT * & projections
    for q in (
        f"Show all {t}",
        f"List all {t}",
        f"Display every row from {t}",
        f"Get all records in {t}",
    ):
        add("select_all", q, f"SELECT * FROM `{t}`")

    for q in (
        f"Show only {name_col} and {n1} from {t}",
        f"Get {name_col} and {n1} of {t}",
        f"List only {name_col}, {n1} from {t}",
    ):
        add("select_cols", q, f"SELECT `{name_col}`, `{n1}` FROM `{t}`")

    add("distinct", f"Show unique {cat_col} from {t}", f"SELECT DISTINCT `{cat_col}` FROM `{t}`")
    add("distinct", f"List distinct {cat_col} values in {t}", f"SELECT DISTINCT `{cat_col}` FROM `{t}`")

    # 2. Numeric & string filters
    for v in rng.sample(domain["nums"][n1], k=min(3, len(domain["nums"][n1]))):
        add("filter", f"Find {t} whose {n1} is greater than {v}", f"SELECT * FROM `{t}` WHERE `{n1}` > {v}")
        add("filter", f"Show {t} with {n1} less than {v}", f"SELECT * FROM `{t}` WHERE `{n1}` < {v}")
        add("filter", f"List {t} where {n1} is at least {v}", f"SELECT * FROM `{t}` WHERE `{n1}` >= {v}")
        add("filter", f"Get {t} where {n1} is at most {v}", f"SELECT * FROM `{t}` WHERE `{n1}` <= {v}")

    for v in rng.sample(domain["nums"][n2], k=min(2, len(domain["nums"][n2]))):
        add("filter", f"Show {t} where {n2} > {v}", f"SELECT * FROM `{t}` WHERE `{n2}` > {v}")
        add("filter", f"Find {t} with {n2} != {v}", f"SELECT * FROM `{t}` WHERE `{n2}` <> {v}")

    v_low, v_high = sorted(rng.sample(domain["nums"][n2], 2))
    add("filter", f"Show {t} where {n2} is between {v_low} and {v_high}", f"SELECT * FROM `{t}` WHERE `{n2}` BETWEEN {v_low} AND {v_high}")
    add("filter", f"Find {t} with {n2} between {v_low} and {v_high}", f"SELECT * FROM `{t}` WHERE `{n2}` BETWEEN {v_low} AND {v_high}")

    cat_vals = domain["strings"][cat_col]
    for cv in cat_vals[:3]:
        add("filter", f"Show {t} where {cat_col} is '{cv}'", f"SELECT * FROM `{t}` WHERE `{cat_col}` = '{cv}'")
        add("filter", f"Find {t} in {cv} {cat_col}", f"SELECT * FROM `{t}` WHERE `{cat_col}` = '{cv}'")
        add("filter", f"Show {t} where {cat_col} is not '{cv}'", f"SELECT * FROM `{t}` WHERE `{cat_col}` <> '{cv}'")

    if len(cat_vals) >= 2:
        c1, c2 = cat_vals[0], cat_vals[1]
        add("filter", f"Show {t} where {cat_col} in '{c1}', '{c2}'", f"SELECT * FROM `{t}` WHERE `{cat_col}` IN ('{c1}', '{c2}')")

    name_val = domain["strings"][name_col][0]
    add("filter", f"Find {t} where {name_col} contains '{name_val[:3]}'", f"SELECT * FROM `{t}` WHERE `{name_col}` LIKE '%{name_val[:3]}%'")
    add("filter", f"Show {t} where {cat_col} is null", f"SELECT * FROM `{t}` WHERE `{cat_col}` IS NULL")
    add("filter", f"Show {t} where {cat_col} is not null", f"SELECT * FROM `{t}` WHERE `{cat_col}` IS NOT NULL")

    if loc_col and loc_col in domain["strings"]:
        for city_v in domain["strings"][loc_col][:3]:
            add("filter", f"Show {t} from {city_v}", f"SELECT * FROM `{t}` WHERE `{loc_col}` = '{city_v}'")
            add("filter", f"List {t} where {loc_col} = '{city_v}'", f"SELECT * FROM `{t}` WHERE `{loc_col}` = '{city_v}'")

    # 3. Compound AND / OR filters
    nv1 = domain["nums"][n1][1]
    nv2 = domain["nums"][n2][1]
    cv1 = cat_vals[0]
    cv2 = cat_vals[1] if len(cat_vals) > 1 else cat_vals[0]
    add(
        "filter_compound",
        f"Show {t} where {n1} > {nv1} and {cat_col} = '{cv1}'",
        f"SELECT * FROM `{t}` WHERE `{n1}` > {nv1} AND `{cat_col}` = '{cv1}'",
    )
    add(
        "filter_compound",
        f"Find {t} where {n1} >= {nv1} and {n2} < {nv2}",
        f"SELECT * FROM `{t}` WHERE `{n1}` >= {nv1} AND `{n2}` < {nv2}",
    )
    add(
        "filter_compound",
        f"Show {t} where {n1} > {nv1} or {n2} < {nv2}",
        f"SELECT * FROM `{t}` WHERE `{n1}` > {nv1} OR `{n2}` < {nv2}",
    )
    add(
        "filter_compound",
        f"Find {t} where {cat_col} = '{cv1}' or {cat_col} = '{cv2}'",
        f"SELECT * FROM `{t}` WHERE `{cat_col}` = '{cv1}' OR `{cat_col}` = '{cv2}'",
    )

    # 4. Aggregates
    add("aggregate", f"Count all {t}", f"SELECT COUNT(*) AS row_count FROM `{t}`")
    add("aggregate", f"How many {t} are there", f"SELECT COUNT(*) AS row_count FROM `{t}`")
    add("aggregate", f"Count {t} where {cat_col} = '{cv1}'", f"SELECT COUNT(*) AS row_count FROM `{t}` WHERE `{cat_col}` = '{cv1}'")
    add("aggregate", f"Find the average {n1} of {t}", f"SELECT AVG(`{n1}`) AS average_value FROM `{t}`")
    add("aggregate", f"Calculate total {n1} of {t}", f"SELECT SUM(`{n1}`) AS total_value FROM `{t}`")
    add("aggregate", f"Show the maximum {n1} in {t}", f"SELECT MAX(`{n1}`) AS extreme_value FROM `{t}`")
    add("aggregate", f"Show the minimum {n1} in {t}", f"SELECT MIN(`{n1}`) AS extreme_value FROM `{t}`")

    # 5. GROUP BY + HAVING
    add("group_by", f"Find the number of {t} in each {cat_col}", f"SELECT `{cat_col}`, COUNT(*) AS row_count FROM `{t}` GROUP BY `{cat_col}`")
    add("group_by", f"Count {t} grouped by {cat_col}", f"SELECT `{cat_col}`, COUNT(*) AS row_count FROM `{t}` GROUP BY `{cat_col}`")
    add("group_by", f"Show average {n1} for each {cat_col} in {t}", f"SELECT `{cat_col}`, AVG(`{n1}`) AS average_value FROM `{t}` GROUP BY `{cat_col}`")
    add("group_by", f"Show total {n1} per {cat_col} in {t}", f"SELECT `{cat_col}`, SUM(`{n1}`) AS total_value FROM `{t}` GROUP BY `{cat_col}`")
    add(
        "group_by",
        f"Show total {n1} per {cat_col} in {t} ordered by total_value desc",
        f"SELECT `{cat_col}`, SUM(`{n1}`) AS total_value FROM `{t}` GROUP BY `{cat_col}` ORDER BY total_value DESC",
    )
    add(
        "group_by",
        f"Find {cat_col} with average {n1} greater than {nv1} in {t}",
        f"SELECT `{cat_col}`, AVG(`{n1}`) AS average_value FROM `{t}` GROUP BY `{cat_col}` HAVING AVG(`{n1}`) > {nv1}",
    )

    # 6. ORDER BY + LIMIT
    add("order_limit", f"Sort {t} by {n1} in descending order", f"SELECT * FROM `{t}` ORDER BY `{n1}` DESC")
    add("order_limit", f"Sort {t} by {n1} ascending", f"SELECT * FROM `{t}` ORDER BY `{n1}` ASC")
    add("order_limit", f"Show {t} where {n1} > {nv1} ordered by {n1} desc", f"SELECT * FROM `{t}` WHERE `{n1}` > {nv1} ORDER BY `{n1}` DESC")
    for k in (3, 5, 10):
        add("order_limit", f"Show top {k} {t} by {n1}", f"SELECT * FROM `{t}` ORDER BY `{n1}` DESC LIMIT {k}")
        add("order_limit", f"Show bottom {k} {t} by {n1}", f"SELECT * FROM `{t}` ORDER BY `{n1}` ASC LIMIT {k}")

    # 7. JOINs (if multi-table domain)
    if "join" in domain:
        j = domain["join"]
        lt, rt = j["left"], j["right"]
        lo, ro = j["on_left"], j["on_right"]
        lc, rc = j["left_col"], j["right_col"]
        add(
            "join",
            f"Show {rt} {rc} and {lt} {lc}",
            f"SELECT `{rt}`.`{rc}`, `{lt}`.`{lc}` FROM `{lt}` INNER JOIN `{rt}` ON `{lt}`.`{lo}` = `{rt}`.`{ro}`",
        )
        add(
            "join",
            f"Show total {lc} for each {rc} across {lt} and {rt}",
            f"SELECT `{rt}`.`{rc}`, SUM(`{lt}`.`{lc}`) AS total_value FROM `{lt}` INNER JOIN `{rt}` ON `{lt}`.`{lo}` = `{rt}`.`{ro}` GROUP BY `{rt}`.`{rc}`",
        )

    # 8. INSERT / UPDATE / DELETE
    id_v = domain["nums"][id_col][0]
    add(
        "insert",
        f"Insert a row into {t} with {name_col} = '{name_val}', {n1} = {nv1}",
        f"INSERT INTO `{t}` (`{name_col}`, `{n1}`) VALUES ('{name_val}', {nv1})",
    )
    add(
        "insert",
        f"Add a new {s} into {t} with {id_col} = {id_v}, {name_col} = '{name_val}', {cat_col} = '{cv1}'",
        f"INSERT INTO `{t}` (`{id_col}`, `{name_col}`, `{cat_col}`) VALUES ({id_v}, '{name_val}', '{cv1}')",
    )
    add(
        "update",
        f"Update {t} set {n1} = {nv1} where {id_col} = {id_v}",
        f"UPDATE `{t}` SET `{n1}` = {nv1} WHERE `{id_col}` = {id_v}",
    )
    add(
        "update",
        f"Change {cat_col} to '{cv2}' in {t} where {id_col} = {id_v}",
        f"UPDATE `{t}` SET `{cat_col}` = '{cv2}' WHERE `{id_col}` = {id_v}",
    )
    add(
        "update",
        f"Update {t} set {cat_col} = '{cv2}', {n1} = {nv1} where {name_col} = '{name_val}'",
        f"UPDATE `{t}` SET `{cat_col}` = '{cv2}', `{n1}` = {nv1} WHERE `{name_col}` = '{name_val}'",
    )
    add(
        "delete",
        f"Delete from {t} where {id_col} = {id_v}",
        f"DELETE FROM `{t}` WHERE `{id_col}` = {id_v}",
    )
    add(
        "delete",
        f"Remove {s} with {id_col} = {id_v}",
        f"DELETE FROM `{t}` WHERE `{id_col}` = {id_v}",
    )

    # 9. DDL
    add("ddl", f"Add column notes VARCHAR(100) to {t}", f"ALTER TABLE `{t}` ADD COLUMN `notes` VARCHAR(100)")
    add("ddl", f"Drop column {cat_col} from {t}", f"ALTER TABLE `{t}` DROP COLUMN `{cat_col}`")
    add("ddl", f"Rename column {name_col} to full_name in {t}", f"ALTER TABLE `{t}` RENAME COLUMN `{name_col}` TO `full_name`")
    add("ddl", f"Drop table {t}", f"DROP TABLE `{t}`")

    add_variants("select_all", (
        f"Return every row in {t}",
        f"Show me the full contents of {t}",
        f"Retrieve all {t} records",
        f"I want to see every {s} in the database",
        f"Give me everything from the {t} table",
        f"Fetch all rows from the {t} table",
    ), f"SELECT * FROM `{t}`")
    add_variants("select_cols", (
        f"Return the {name_col} and {n1} columns for {t}",
        f"What are the {name_col} and {n1} values for each {s}",
        f"Fetch {name_col} together with {n1} from {t}",
        f"I only need {name_col} and {n1} for {t}",
        f"Display {name_col} plus {n1} for every {s}",
    ), f"SELECT `{name_col}`, `{n1}` FROM `{t}`")
    add_variants("distinct", (
        f"What different {cat_col} values appear in {t}",
        f"Return each {cat_col} only once from {t}",
        f"Which {cat_col} values are represented in {t}",
        f"Show me the unique {cat_col} options for {t}",
    ), f"SELECT DISTINCT `{cat_col}` FROM `{t}`")

    for value in domain["nums"][n1]:
        comparisons = {
            ">": (
                f"Give me {t} whose {n1} exceeds {value}",
                f"Which {t} have a {n1} above {value}",
                f"Return {t} with {n1} greater than {value}",
                f"Find every {t} where {n1} is over {value}",
                f"Show me {t} with a {n1} higher than {value}",
            ),
            "<": (
                f"Give me {t} whose {n1} is below {value}",
                f"Which {t} have a {n1} under {value}",
                f"Return {t} with {n1} less than {value}",
                f"Find every {t} where {n1} is lower than {value}",
                f"Show me {t} with a {n1} beneath {value}",
            ),
            ">=": (
                f"List {t} with {n1} of at least {value}",
                f"Find {t} whose {n1} is no less than {value}",
                f"Return {t} where {n1} is greater than or equal to {value}",
            ),
            "<=": (
                f"List {t} with {n1} no higher than {value}",
                f"Find {t} whose {n1} is at most {value}",
                f"Return {t} where {n1} is less than or equal to {value}",
            ),
        }
        for operator, questions in comparisons.items():
            add_variants(
                "filter",
                questions,
                f"SELECT * FROM `{t}` WHERE `{n1}` {operator} {value}",
            )

    for value in domain["nums"][n2]:
        for operator, questions in {
            ">": (
                f"Show {t} with {n2} above {value}",
                f"Which {t} have {n2} greater than {value}",
            ),
            "<": (
                f"List {t} with {n2} below {value}",
                f"Find {t} whose {n2} is under {value}",
            ),
            ">=": (
                f"Return {t} with {n2} at least {value}",
                f"Find {t} whose {n2} is no less than {value}",
            ),
            "<=": (
                f"Show {t} whose {n2} is at most {value}",
                f"List {t} with {n2} no greater than {value}",
            ),
        }.items():
            add_variants(
                "filter",
                questions,
                f"SELECT * FROM `{t}` WHERE `{n2}` {operator} {value}",
            )

    low, high = min(domain["nums"][n2][0], domain["nums"][n2][-1]), max(
        domain["nums"][n2][0], domain["nums"][n2][-1]
    )
    add_variants("filter", (
        f"Find {t} with {n2} from {low} through {high}",
        f"Return {t} whose {n2} falls between {low} and {high}",
        f"Show {t} with {n2} in the range {low} to {high}",
        f"Which {t} have {n2} no lower than {low} and no higher than {high}",
    ), f"SELECT * FROM `{t}` WHERE `{n2}` BETWEEN {low} AND {high}")

    for value in cat_vals:
        add_variants("filter", (
            f"Give me {t} in the {cat_col} '{value}'",
            f"Find rows in {t} where {cat_col} equals '{value}'",
            f"Which {t} belong to {value} {cat_col}",
            f"Return {t} with {cat_col} set to '{value}'",
        ), f"SELECT * FROM `{t}` WHERE `{cat_col}` = '{value}'")
        add_variants("filter", (
            f"Find {t} that are not in {value} {cat_col}",
            f"Return {t} where {cat_col} is different from '{value}'",
        ), f"SELECT * FROM `{t}` WHERE `{cat_col}` <> '{value}'")

    add_variants("filter", (
        f"Find {t} with no {cat_col} value",
        f"Return {t} where {cat_col} has no value",
        f"Which {t} have a missing {cat_col}",
    ), f"SELECT * FROM `{t}` WHERE `{cat_col}` IS NULL")
    add_variants("filter", (
        f"Find {t} where {cat_col} has a value",
        f"Return {t} with a populated {cat_col}",
        f"Which {t} have a {cat_col} recorded",
    ), f"SELECT * FROM `{t}` WHERE `{cat_col}` IS NOT NULL")

    if loc_col and loc_col in domain["strings"]:
        for city in domain["strings"][loc_col]:
            add_variants("filter", (
                f"Find {t} located in {city}",
                f"Return {t} whose {loc_col} is '{city}'",
                f"Which {t} are based in {city}",
            ), f"SELECT * FROM `{t}` WHERE `{loc_col}` = '{city}'")

    add_variants("filter_compound", (
        f"Return {t} matching both {n1} above {nv1} and {cat_col} '{cv1}'",
        f"Find {t} where {cat_col} is '{cv1}' and {n1} exceeds {nv1}",
        f"Show {t} with {n1} greater than {nv1} as well as {cat_col} equal to '{cv1}'",
    ), f"SELECT * FROM `{t}` WHERE `{n1}` > {nv1} AND `{cat_col}` = '{cv1}'")
    add_variants("filter_compound", (
        f"Find {t} where either {n1} is above {nv1} or {n2} is below {nv2}",
        f"Return {t} with {n1} greater than {nv1} or {n2} less than {nv2}",
        f"Show {t} if {n1} exceeds {nv1} or {n2} falls under {nv2}",
    ), f"SELECT * FROM `{t}` WHERE `{n1}` > {nv1} OR `{n2}` < {nv2}")
    add_variants("filter_compound", (
        f"Find {t} in {cv1} {cat_col} or {cv2} {cat_col}",
        f"Return {t} whose {cat_col} is either '{cv1}' or '{cv2}'",
        f"Show {t} matching {cat_col} '{cv1}' or '{cv2}'",
    ), f"SELECT * FROM `{t}` WHERE `{cat_col}` = '{cv1}' OR `{cat_col}` = '{cv2}'")

    add_variants("aggregate", (
        f"What is the total number of {t}",
        f"Report how many {t} records there are",
        f"Return the row count for {t}",
        f"How many rows does the {t} table contain",
    ), f"SELECT COUNT(*) AS row_count FROM `{t}`")
    add_variants("aggregate", (
        f"What is the mean {n1} across {t}",
        f"Compute the average value of {n1} in {t}",
        f"Tell me the typical {n1} for {t}",
        f"Return the average {n1} across all {t}",
    ), f"SELECT AVG(`{n1}`) AS average_value FROM `{t}`")
    add_variants("aggregate", (
        f"What is the combined {n1} for all {t}",
        f"Add up the {n1} values in {t}",
        f"Calculate the sum of {n1} across {t}",
        f"Return the total sum of {n1} for {t}",
    ), f"SELECT SUM(`{n1}`) AS total_value FROM `{t}`")
    add_variants("aggregate", (
        f"What is the highest {n1} among {t}",
        f"Find the greatest {n1} recorded in {t}",
        f"Return the largest {n1} value for {t}",
        f"What is the maximum {n1} found in {t}",
    ), f"SELECT MAX(`{n1}`) AS extreme_value FROM `{t}`")
    add_variants("aggregate", (
        f"What is the lowest {n1} among {t}",
        f"Find the smallest {n1} recorded in {t}",
        f"Return the least {n1} value for {t}",
        f"What is the minimum {n1} found in {t}",
    ), f"SELECT MIN(`{n1}`) AS extreme_value FROM `{t}`")

    add_variants("group_by", (
        f"Break down the number of {t} by {cat_col}",
        f"Give me a count of {t} for every {cat_col}",
        f"How many {t} are there per {cat_col}",
    ), f"SELECT `{cat_col}`, COUNT(*) AS row_count FROM `{t}` GROUP BY `{cat_col}`")
    add_variants("group_by", (
        f"Report the mean {n1} grouped by {cat_col} for {t}",
        f"Compare average {n1} across each {cat_col} in {t}",
        f"For every {cat_col}, calculate average {n1} in {t}",
    ), f"SELECT `{cat_col}`, AVG(`{n1}`) AS average_value FROM `{t}` GROUP BY `{cat_col}`")
    add_variants("group_by", (
        f"Break down total {n1} by {cat_col} in {t}",
        f"How much {n1} is there for each {cat_col} in {t}",
        f"Calculate a {n1} sum for every {cat_col} in {t}",
    ), f"SELECT `{cat_col}`, SUM(`{n1}`) AS total_value FROM `{t}` GROUP BY `{cat_col}`")
    add_variants("group_by", (
        f"Show {cat_col} groups in {t} where average {n1} is above {nv1}",
        f"Which {cat_col} groups have a mean {n1} greater than {nv1} in {t}",
        f"Find {cat_col} values whose average {n1} exceeds {nv1} for {t}",
    ), f"SELECT `{cat_col}`, AVG(`{n1}`) AS average_value FROM `{t}` GROUP BY `{cat_col}` HAVING AVG(`{n1}`) > {nv1}")

    add_variants("order_limit", (
        f"Order {t} from highest to lowest {n1}",
        f"Rank {t} by {n1}, largest first",
        f"Put {t} in descending {n1} order",
        f"Sort the {t} table from most to least {n1}",
    ), f"SELECT * FROM `{t}` ORDER BY `{n1}` DESC")
    add_variants("order_limit", (
        f"Order {t} from lowest to highest {n1}",
        f"Rank {t} by {n1}, smallest first",
        f"Put {t} in ascending {n1} order",
        f"Sort the {t} table from least to most {n1}",
    ), f"SELECT * FROM `{t}` ORDER BY `{n1}` ASC")
    for count in (3, 5, 10):
        add_variants("order_limit", (
            f"Give me the {count} {t} with the greatest {n1}",
            f"Show the {count} highest-{n1} {t}",
            f"Return the top {count} {t} ranked by {n1}",
        ), f"SELECT * FROM `{t}` ORDER BY `{n1}` DESC LIMIT {count}")
        add_variants("order_limit", (
            f"Give me the {count} {t} with the smallest {n1}",
            f"Show the {count} lowest-{n1} {t}",
            f"Return the bottom {count} {t} ranked by {n1}",
        ), f"SELECT * FROM `{t}` ORDER BY `{n1}` ASC LIMIT {count}")

    if "join" in domain:
        join = domain["join"]
        left, right = join["left"], join["right"]
        on_left, on_right = join["on_left"], join["on_right"]
        left_col, right_col = join["left_col"], join["right_col"]
        join_sql = (
            f"SELECT `{right}`.`{right_col}`, `{left}`.`{left_col}` "
            f"FROM `{left}` INNER JOIN `{right}` "
            f"ON `{left}`.`{on_left}` = `{right}`.`{on_right}`"
        )
        add_variants("join", (
            f"Match {left} with {right} and show {right_col} alongside {left_col}",
            f"Combine {left} and {right} using their {on_left} fields",
            f"Show {left_col} from {left} together with {right_col} from {right}",
            f"Link {left} to {right} by {on_left} and return both related values",
        ), join_sql)
        add_variants("join", (
            f"Count {left} for each {right_col} in {right}",
            f"How many {left} belong to each {right_col} from {right}",
        ), (
            f"SELECT `{right}`.`{right_col}`, COUNT(*) AS row_count "
            f"FROM `{left}` INNER JOIN `{right}` "
            f"ON `{left}`.`{on_left}` = `{right}`.`{on_right}` "
            f"GROUP BY `{right}`.`{right_col}`"
        ))
        add_variants("subquery", (
            f"Find {right} that exist in {left}",
            f"Show {right} that have matching {left} records",
        ), (
            f"SELECT * FROM `{right}` WHERE `{on_right}` IN "
            f"(SELECT `{on_left}` FROM `{left}`)"
        ))

    # Scalar subqueries (works across any schema!)
    add_variants("subquery", (
        f"Show {t} with {n1} above the average {n1}",
        f"Find {t} whose {n1} exceeds the average {n1}",
        f"Which {t} have {n1} greater than the mean {n1}",
        f"List {t} having {n1} higher than average",
    ), f"SELECT * FROM `{t}` WHERE `{n1}` > (SELECT AVG(`{n1}`) FROM `{t}`)")
    add_variants("subquery", (
        f"Show {t} with {n1} below the average {n1}",
        f"Find {t} whose {n1} is less than the mean {n1}",
        f"Which {t} have {n1} under average",
    ), f"SELECT * FROM `{t}` WHERE `{n1}` < (SELECT AVG(`{n1}`) FROM `{t}`)")
    add_variants("subquery", (
        f"Find {t} whose {n1} equals the maximum {n1}",
        f"Show the {s} record matching the highest {n1}",
    ), f"SELECT * FROM `{t}` WHERE `{n1}` = (SELECT MAX(`{n1}`) FROM `{t}`)")

    add_variants("insert", (
        f"Create a {s} record with {name_col} '{name_val}' and {n1} {nv1}",
        f"Add a {s} named '{name_val}' to {t} with {n1} set to {nv1}",
        f"Save a new {s} row in {t}: {name_col} is '{name_val}', {n1} is {nv1}",
    ), f"INSERT INTO `{t}` (`{name_col}`, `{n1}`) VALUES ('{name_val}', {nv1})")
    add_variants("update", (
        f"Set {n1} to {nv1} for the {t} row with {id_col} {id_v}",
        f"Change the {n1} value to {nv1} in {t} for {id_col} {id_v}",
        f"For {t} record {id_v}, make {n1} equal to {nv1}",
    ), f"UPDATE `{t}` SET `{n1}` = {nv1} WHERE `{id_col}` = {id_v}")
    add_variants("update", (
        f"Change {name_col} '{name_val}' in {t} to {cat_col} '{cv2}'",
        f"Set {cat_col} to '{cv2}' for the {t} record named '{name_val}'",
        f"Update the {t} row with {name_col} '{name_val}' so {cat_col} is '{cv2}'",
    ), f"UPDATE `{t}` SET `{cat_col}` = '{cv2}' WHERE `{name_col}` = '{name_val}'")
    add_variants("delete", (
        f"Erase the {t} row where {id_col} equals {id_v}",
        f"Remove the {s} record numbered {id_v} from {t}",
        f"Delete the {s} with {id_col} {id_v}",
    ), f"DELETE FROM `{t}` WHERE `{id_col}` = {id_v}")
    add_variants("ddl", (
        f"Add a VARCHAR field called notes to {t}",
        f"Extend {t} with a notes column of type VARCHAR(100)",
    ), f"ALTER TABLE `{t}` ADD COLUMN `notes` VARCHAR(100)")
    add_variants("ddl", (
        f"Remove the {cat_col} field from {t}",
        f"Delete column {cat_col} on table {t}",
    ), f"ALTER TABLE `{t}` DROP COLUMN `{cat_col}`")
    add_variants("ddl", (
        f"Change the {name_col} column name to full_name on {t}",
        f"Rename {t}.{name_col} as full_name",
    ), f"ALTER TABLE `{t}` RENAME COLUMN `{name_col}` TO `full_name`")

    return samples


DATABASE_QA_TOPICS = [
    (
        "A primary key uniquely identifies each row in a table and cannot contain duplicate or NULL values.",
        [
            "What is a primary key?",
            "Define a primary key in a database.",
            "Why does a table use a primary key?",
            "What does primary key mean?",
        ],
        "How does a primary key identify records?",
    ),
    (
        "A foreign key references a key in another table to connect related rows and help enforce referential integrity.",
        [
            "What is a foreign key?",
            "Explain foreign keys in a relational database.",
            "Why would I use a foreign key?",
            "What does a foreign key do?",
            "How can one table reference related rows in another table?",
        ],
        "What constraint links a row to a key in another table?",
    ),
    (
        "A database index can speed up lookups and sorting, but it uses storage and can make writes slower.",
        [
            "What is a database index?",
            "How does an index help a query?",
            "Why add an index to a table?",
            "Explain indexing in SQL.",
        ],
        "What is the trade-off when adding an index?",
    ),
    (
        "Normalization organizes data into related tables to reduce duplication and prevent update anomalies.",
        [
            "What is database normalization?",
            "Why normalize relational tables?",
            "Explain normalization in a database.",
            "What problem does normalization solve?",
        ],
        "How does normalization help avoid duplicated data?",
    ),
    (
        "A join combines rows from tables using a related column or another join condition.",
        [
            "What is a SQL join?",
            "Why do database queries use joins?",
            "Explain joining two tables.",
            "How does a join combine data?",
        ],
        "What does JOIN mean in SQL?",
    ),
    (
        "An INNER JOIN keeps rows that match on both sides; a LEFT JOIN also keeps every left-side row and fills unmatched right-side columns with NULL.",
        [
            "What is the difference between INNER JOIN and LEFT JOIN?",
            "Compare a left join with an inner join.",
            "When should I use a LEFT JOIN instead of INNER JOIN?",
            "How do INNER and LEFT joins treat unmatched rows?",
            "Which join keeps unmatched rows from the left table?",
        ],
        "What join keeps every left-side row even when no match exists?",
    ),
    (
        "WHERE filters individual rows before grouping; HAVING filters groups after GROUP BY.",
        [
            "What is the difference between WHERE and HAVING?",
            "When should I use HAVING instead of WHERE?",
            "Explain WHERE versus HAVING in SQL.",
            "Does HAVING run before or after GROUP BY?",
        ],
        "How are WHERE and HAVING filters different?",
    ),
    (
        "GROUP BY collects rows with the same values in selected columns so aggregate functions can summarize each group.",
        [
            "What does GROUP BY do?",
            "Explain grouping rows in SQL.",
            "Why use GROUP BY with COUNT?",
            "How does SQL summarize data by category?",
        ],
        "What happens to rows when a query groups them?",
    ),
    (
        "NULL represents a missing or unknown value; use IS NULL or IS NOT NULL to test it, not equality with NULL.",
        [
            "What does NULL mean in SQL?",
            "How do I find rows with a missing value?",
            "Why should I use IS NULL instead of equals NULL?",
            "Is NULL the same as zero or an empty string?",
            "How should a query check for unknown values?",
        ],
        "How do I test whether a database field has a NULL value?",
    ),
    (
        "ACID describes transaction properties: atomicity, consistency, isolation, and durability.",
        [
            "What does ACID mean in databases?",
            "Name the four ACID properties.",
            "Explain ACID transactions.",
            "What properties should a reliable transaction have?",
        ],
        "Which four properties are summarized by ACID?",
    ),
    (
        "A transaction groups database operations into one unit that can be committed together or rolled back on failure.",
        [
            "What is a database transaction?",
            "Why use a transaction?",
            "Explain commit and rollback.",
            "What happens when a transaction is rolled back?",
        ],
        "How does a transaction keep a group of changes together?",
    ),
    (
        "SQL injection is an attack that tries to alter a query through untrusted input; use parameterized queries instead of string concatenation.",
        [
            "What is SQL injection?",
            "How can an application prevent SQL injection?",
            "Why are parameterized queries safer?",
            "What is the safe way to put user input into SQL?",
            "How do bound parameters protect database queries?",
        ],
        "How can bound parameters stop user input from changing SQL?",
    ),
    (
        "Relational databases organize structured data into tables with defined relationships; NoSQL databases use other models suited to different data and access patterns.",
        [
            "What is the difference between SQL and NoSQL databases?",
            "Compare relational and NoSQL databases.",
            "How does a relational database differ from NoSQL?",
            "When might a team consider a NoSQL database?",
        ],
        "What distinguishes a relational database from a NoSQL one?",
    ),
    (
        "A database schema describes the structure of a database, including tables, columns, data types, and relationships.",
        [
            "What is a database schema?",
            "What information does a schema contain?",
            "Explain table schemas.",
            "Why does a database need a schema?",
        ],
        "What does the schema tell you about a database?",
    ),
    (
        "An aggregate function computes a summary across rows, for example COUNT, SUM, AVG, MIN, or MAX.",
        [
            "What is an aggregate function in SQL?",
            "Give examples of SQL aggregate functions.",
            "How does COUNT differ from SUM?",
            "What do AVG, MIN, and MAX calculate?",
            "Which SQL functions summarize multiple rows?",
        ],
        "Which functions calculate a total or average across SQL rows?",
    ),
    (
        "DDL changes database structures, such as tables; DML reads or changes the data stored in those structures.",
        [
            "What is the difference between DDL and DML?",
            "Is CREATE TABLE DDL or DML?",
            "How are database structure commands different from data commands?",
            "What do DDL and DML stand for?",
        ],
        "Which category includes commands that alter table structure?",
    ),
]


def _build_database_qa_examples():
    training = []
    validation = []
    for answer, training_questions, validation_question in DATABASE_QA_TOPICS:
        for question in training_questions:
            normalized_question = question[0].lower() + question[1:]
            for prompt in (
                question,
                f"In simple terms, {normalized_question}",
                f"I'm learning databases. {normalized_question}",
            ):
                training.append({
                    "category": "database_qa",
                    "task": "database_qa",
                    "schema": {},
                    "question": prompt,
                    "answer": answer,
                })
        validation.append({
            "category": "database_qa",
            "task": "database_qa",
            "schema": {},
            "question": validation_question,
            "answer": answer,
        })
    return training, validation


def _example_key(item):
    schema_key = tuple(
        (table.casefold(), tuple(column.casefold() for column in columns))
        for table, columns in item.get("schema", {}).items()
    )
    return (
        item["question"].casefold(),
        item.get("sql", item.get("answer", "")).casefold(),
        schema_key,
        item.get("dialect", "sqlite").casefold(),
    )


def generate_datasets(seed=42):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    train_samples = []
    for domain in TRAIN_DOMAINS:
        train_samples.extend(_build_examples_for_domain(domain, rng))

    val_samples = []
    for domain in VAL_DOMAINS:
        val_samples.extend(_build_examples_for_domain(domain, rng))

    database_qa_train, database_qa_val = _build_database_qa_examples()
    train_samples.extend(database_qa_train)
    val_samples.extend(database_qa_val)

    # Deduplicate by (question, sql)
    seen = set()
    unique_train = []
    for item in train_samples:
        key = _example_key(item)
        if key not in seen:
            seen.add(key)
            unique_train.append(item)

    unique_val = []
    for item in val_samples:
        key = _example_key(item)
        if key not in seen:
            seen.add(key)
            unique_val.append(item)

    rng.shuffle(unique_train)
    rng.shuffle(unique_val)
    for item in (
        CUSTOM_TRAINING_EXAMPLES
        + POSITIONAL_INSERT_TRAINING_EXAMPLES
        + TARGETED_EMPLOYEE_EXAMPLES
        + WORKBENCH_EMPLOYEE_EXAMPLES
    ):
        key = _example_key(item)
        if key not in seen:
            seen.add(key)
            unique_train.append(item)

    train_path = RAW_DIR / "train.jsonl"
    val_path = RAW_DIR / "val.jsonl"

    with open(train_path, "w", encoding="utf-8") as f:
        for item in unique_train:
            f.write(json.dumps(item) + "\n")

    with open(val_path, "w", encoding="utf-8") as f:
        for item in unique_val:
            f.write(json.dumps(item) + "\n")

    print(f"Generated {len(unique_train)} train examples -> {train_path}")
    print(f"Generated {len(unique_val)} val examples -> {val_path}")
    return train_path, val_path


if __name__ == "__main__":
    generate_datasets()
