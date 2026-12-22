import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from database import mysql_db
from database.adapter import DatabaseAdapter
from database.mysql_db import _parse_generated_write, is_read_only_select
from database.setup_db import setup_database
from model.grounding import build_schema_prompt_and_bindings, reconstruct_sql
from model.llm_engine import detect_llm_config
from model.query_generator import (
    _delete_sql,
    _literal,
    _top_products_sql,
    generate_sql,
    generate_sql_detailed,
)
from model.transformer import Transformer
from tokenizer.custom_tokenizer import CustomTokenizer


class TopProductsQueryTests(unittest.TestCase):
    def test_builds_top_five_query_from_products_schema(self):
        query = _top_products_sql(
            "Show me the top 5 products with the highest sales.",
            {"products": ["product_id", "product_name", "sales"]},
        )

        self.assertEqual(
            query,
            "SELECT `product_name`, SUM(`sales`) AS total_sales "
            "FROM `products` GROUP BY `product_name` "
            "ORDER BY total_sales DESC LIMIT 5",
        )

    def test_uses_live_table_and_column_names(self):
        query = _top_products_sql(
            "Show the top 3 products by highest sales",
            {"order_items": ["product", "revenue"]},
        )

        self.assertIn("SUM(`revenue`)", query)
        self.assertIn("FROM `order_items`", query)
        self.assertTrue(query.endswith("LIMIT 3"))

    def test_returns_none_for_unmatched_intent(self):
        self.assertIsNone(
            _top_products_sql(
                "Show all customers",
                {"customers": ["customer_id", "name"]},
            )
        )

    def test_rejects_non_select_and_side_effecting_selects(self):
        unsafe_queries = [
            "CREATE TABLE products (id INT)",
            "SELECT * FROM products; DELETE FROM products",
            "SELECT * FROM products INTO OUTFILE '/tmp/result'",
            "SELECT * FROM products FOR UPDATE",
            "SELECT * FROM products -- comment",
            "SELECT * FROM products; PRAGMA table_info(products)",
        ]

        for query in unsafe_queries:
            with self.subTest(query=query):
                self.assertFalse(is_read_only_select(query))

    def test_accepts_single_select_and_cte(self):
        self.assertTrue(
            is_read_only_select("SELECT product_name, sales FROM products;")
        )
        self.assertTrue(
            is_read_only_select(
                "WITH top_emp AS (SELECT * FROM employees) SELECT * FROM top_emp;"
            )
        )

    def test_parses_conditional_update_as_bound_values(self):
        operation = _parse_generated_write(
            "UPDATE products SET sales = 15000 WHERE product_name = 'Laptop'",
            {"products": ["product_id", "product_name", "sales"]},
        )

        self.assertEqual(operation["operation"], "UPDATE")
        self.assertEqual(operation["table"], "products")
        self.assertEqual(operation["changes"], {"sales": 15000})
        self.assertEqual(
            operation["conditions"],
            {"product_name": ("product_name", "=", "Laptop")},
        )

    def test_parses_single_row_insert(self):
        operation = _parse_generated_write(
            "INSERT INTO products (product_name, sales) VALUES ('Laptop, 15-inch', 15000)",
            {"products": ["product_id", "product_name", "sales"]},
        )

        self.assertEqual(operation["operation"], "INSERT")
        self.assertEqual(
            operation["values"],
            {"product_name": "Laptop, 15-inch", "sales": 15000},
        )

    def test_rejects_unsafe_or_unscoped_write_statements(self):
        unsafe_queries = [
            "UPDATE products SET sales = 0",
            "DELETE FROM products",
            "DELETE FROM products WHERE unknown_column = 1",
            "DELETE FROM products WHERE product_id = 7 OR sales < 10",
            "UPDATE products SET sales = 0 WHERE product_id = 1; DELETE FROM products",
            "UPDATE products SET sales = (SELECT MAX(sales) FROM products) WHERE product_id = 1",
            "UPDATE unknown_table SET sales = 1 WHERE product_id = 1",
        ]

        for query in unsafe_queries:
            with self.subTest(query=query):
                with self.assertRaises(ValueError):
                    _parse_generated_write(
                        query,
                        {"products": ["product_id", "product_name", "sales"]},
                    )

    def test_parses_conditional_delete(self):
        operation = _parse_generated_write(
            "DELETE FROM products WHERE product_id = 7",
            {"products": ["product_id", "product_name", "sales"]},
        )

        self.assertEqual(operation["operation"], "DELETE")
        self.assertEqual(operation["table"], "products")
        self.assertEqual(
            operation["conditions"],
            {"product_id": ("product_id", "=", 7)},
        )

    def test_previews_and_applies_comparison_delete(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "comparison_delete.db"
            connection = sqlite3.connect(db_file)
            try:
                connection.execute(
                    "CREATE TABLE employees (employee_id INTEGER PRIMARY KEY, salary REAL)"
                )
                connection.executemany(
                    "INSERT INTO employees (employee_id, salary) VALUES (?, ?)",
                    [(1, 400), (2, 500), (3, 600)],
                )
                connection.commit()
            finally:
                connection.close()

            adapter = DatabaseAdapter(backend="sqlite", sqlite_path=db_file)
            schema = {"employees": ["employee_id", "salary"]}
            operation, matched_rows = adapter.preview_generated_write(
                "DELETE FROM employees WHERE salary < 500",
                schema,
            )

            self.assertEqual(matched_rows, 1)
            self.assertEqual(
                operation["conditions"],
                {"salary": ("salary", "<", 500)},
            )
            affected = adapter.execute_generated_write(operation)
            self.assertEqual(affected, 1)

            _, remaining_rows = adapter.execute_query(
                "SELECT salary FROM employees ORDER BY salary"
            )
            self.assertEqual(remaining_rows, [(500.0,), (600.0,)])

    @patch("database.mysql_db.get_connection")
    def test_mysql_comparison_delete_uses_bound_values(self, get_connection):
        connection = get_connection.return_value
        connection.cursor.return_value.fetchone.return_value = (1,)
        connection.cursor.return_value.rowcount = 1
        schema = {"employees": ["employee_id", "salary"]}
        sql = "DELETE FROM employees WHERE salary < 500"

        operation, matched_rows = mysql_db.preview_generated_write(sql, schema)
        affected = mysql_db.execute_generated_write(operation)

        cursor = connection.cursor.return_value
        self.assertEqual(matched_rows, 1)
        self.assertEqual(affected, 1)
        self.assertEqual(
            cursor.execute.call_args_list[0].args,
            ("SELECT COUNT(*) FROM `employees` WHERE `salary` < %s", (500,)),
        )
        self.assertEqual(
            cursor.execute.call_args_list[1].args,
            ("DELETE FROM `employees` WHERE `salary` < %s", (500,)),
        )
        connection.commit.assert_called_once()

    @patch("database.mysql_db.get_connection")
    def test_editor_update_uses_bound_values_and_primary_key(self, get_connection):
        connection = get_connection.return_value
        connection.cursor.return_value.rowcount = 1

        affected = mysql_db.update_table_row(
            "products",
            {"product_id": 7},
            {"product_name": "Laptop', 99"},
        )

        cursor = connection.cursor.return_value
        self.assertEqual(affected, 1)
        cursor.execute.assert_called_once_with(
            "UPDATE `products` SET `product_name` = %s WHERE `product_id` = %s",
            ("Laptop', 99", 7),
        )
        connection.commit.assert_called_once()

    @patch("database.mysql_db.get_connection")
    def test_editor_insert_uses_bound_values(self, get_connection):
        connection = get_connection.return_value
        connection.cursor.return_value.rowcount = 1

        affected = mysql_db.insert_table_row(
            "products",
            {"product_name": "Laptop", "sales": 15000},
        )

        cursor = connection.cursor.return_value
        self.assertEqual(affected, 1)
        cursor.execute.assert_called_once_with(
            "INSERT INTO `products` (`product_name`, `sales`) VALUES (%s, %s)",
            ("Laptop", 15000),
        )
        connection.commit.assert_called_once()

    @patch("database.mysql_db.get_connection")
    def test_editor_delete_uses_bound_primary_key(self, get_connection):
        connection = get_connection.return_value
        connection.cursor.return_value.rowcount = 1

        affected = mysql_db.delete_table_row("employees", {"employee_id": 42})

        cursor = connection.cursor.return_value
        self.assertEqual(affected, 1)
        cursor.execute.assert_called_once_with(
            "DELETE FROM `employees` WHERE `employee_id` = %s",
            (42,),
        )
        connection.commit.assert_called_once()

    def test_editor_delete_requires_a_primary_key(self):
        with self.assertRaises(ValueError):
            mysql_db.delete_table_row("employees", {})


class SchemaAwareSelectTests(unittest.TestCase):
    schema = {
        "employees": ["employee_id", "name", "age", "department", "salary", "city"],
        "products": ["product_id", "product_name", "sales"],
        "customers": ["customer_id", "name", "age", "city"],
        "orders": ["order_id", "customer_id", "product_id", "amount"],
    }

    def test_builds_schema_grounded_filters_and_aggregates_without_model(self):
        cases = [
            (
                "Find employees whose salary is greater than 50000",
                "SELECT * FROM `employees` WHERE `salary` > 50000",
            ),
            (
                "Show employees from Chennai",
                "SELECT * FROM `employees` WHERE `city` = 'Chennai'",
            ),
            (
                "Find the average employee salary",
                "SELECT AVG(`salary`) AS average_value FROM `employees`",
            ),
            (
                "Find the number of employees in each department",
                "SELECT `department`, COUNT(*) AS row_count FROM `employees` GROUP BY `department`",
            ),
            (
                "Sort employees by salary in descending order",
                "SELECT * FROM `employees` ORDER BY `salary` DESC",
            ),
            (
                "Show only name and age from employees",
                "SELECT `name`, `age` FROM `employees`",
            ),
            (
                "Show employees where age is between 20 and 30",
                "SELECT * FROM `employees` WHERE `age` BETWEEN 20 AND 30",
            ),
            (
                "Find employees older than 30",
                "SELECT * FROM `employees` WHERE `age` > 30",
            ),
            (
                "Show the maximum salary",
                "SELECT MAX(`salary`) AS extreme_value FROM `employees`",
            ),
            (
                "Show unique department from employees",
                "SELECT DISTINCT `department` FROM `employees`",
            ),
        ]
        for question, expected in cases:
            with self.subTest(question=question):
                self.assertEqual(
                    generate_sql(question, self.schema, None, None, None, llm_config={}),
                    expected,
                )

        parsed_orders = _parse_generated_write(
            "CREATE TABLE `orders` (order_id INTEGER PRIMARY KEY, order_name VARCHAR(255), location VARCHAR(255))",
            {"employees": ["employee_id", "name"]},
        )
        self.assertEqual(parsed_orders["operation"], "CREATE_TABLE")
        self.assertEqual(
            parsed_orders["sql"],
            "CREATE TABLE `orders` (`order_id` INTEGER PRIMARY KEY, `order_name` VARCHAR(255), `location` VARCHAR(255))",
        )

    def test_supports_or_and_compound_filters(self):
        sql = generate_sql(
            "Show employees where salary > 50000 or age < 20",
            self.schema,
            None,
            None,
            None,
            llm_config={},
        )
        self.assertEqual(
            sql,
            "SELECT * FROM `employees` WHERE `salary` > 50000 OR `age` < 20",
        )

    def test_supports_two_table_join_queries(self):
        sql = generate_sql(
            "Show customers name and orders amount",
            self.schema,
            None,
            None,
            None,
            llm_config={},
        )
        self.assertIn("INNER JOIN", sql)
        self.assertIn("`customers`.`customer_id` = `orders`.`customer_id`", sql)

    def test_rejects_unknown_table(self):
        with self.assertRaisesRegex(ValueError, "invoices.*active database schema"):
            generate_sql("Show all invoices", self.schema, None, None, None, llm_config={})

    def test_natural_language_schema_operation_is_converted_to_sql(self):
        cases = [
            (
                "Create table students with columns (id INT PRIMARY KEY, name VARCHAR(50))",
                "CREATE TABLE `students` (id INT PRIMARY KEY, name VARCHAR(50))",
            ),
            (
                "create new table name orders of colums of order_id as(integer  primary_key), order name(string),location(string)",
                "CREATE TABLE `orders` (order_id INTEGER PRIMARY KEY, order_name VARCHAR(255), location VARCHAR(255))",
            ),
            (
                "Add column grade INT to employees",
                "ALTER TABLE `employees` ADD COLUMN `grade` INT",
            ),
            (
                "Add column phone as string to employees",
                "ALTER TABLE `employees` ADD COLUMN `phone` VARCHAR(255)",
            ),
            (
                "Drop column city from employees",
                "ALTER TABLE `employees` DROP COLUMN `city`",
            ),
        ]
        for question, expected in cases:
            with self.subTest(question=question):
                self.assertEqual(
                    generate_sql(question, self.schema, None, None, None, llm_config={}),
                    expected,
                )

        parsed_orders = _parse_generated_write(
            "CREATE TABLE `orders` (order_id INTEGER PRIMARY KEY, order_name VARCHAR(255), location VARCHAR(255))",
            {"employees": ["employee_id", "name"]},
        )
        self.assertEqual(parsed_orders["operation"], "CREATE_TABLE")
        self.assertEqual(
            parsed_orders["sql"],
            "CREATE TABLE `orders` (`order_id` INTEGER PRIMARY KEY, `order_name` VARCHAR(255), `location` VARCHAR(255))",
        )

    def test_update_and_insert_work_without_external_model(self):
        with self.assertRaisesRegex(ValueError, "Specify the values"):
            generate_sql(
                "Insert new row into table employees",
                self.schema,
                None,
                None,
                None,
                llm_config={},
            )

        update_sql = generate_sql(
            "Update employees set city = 'Chennai' where employee_id = 1",
            self.schema,
            None,
            None,
            None,
            llm_config={},
        )
        self.assertEqual(
            update_sql,
            "UPDATE `employees` SET `city` = 'Chennai' WHERE `employee_id` = 1",
        )

    def test_edit_synonym_generates_schema_grounded_update(self):
        cases = [
            (
                "edit id to 42 from table employees where id = 1",
                "UPDATE `employees` SET `employee_id` = 42 WHERE `employee_id` = 1",
            ),
            (
                "edit the employees id of 4 into 1",
                "UPDATE `employees` SET `employee_id` = 1 WHERE `employee_id` = 4",
            ),
        ]
        for question, expected in cases:
            with self.subTest(question=question):
                sql = generate_sql(
                    question,
                    self.schema,
                    None,
                    None,
                    None,
                    llm_config={},
                )
                self.assertEqual(sql, expected)

    def test_edit_without_value_or_row_filter_requests_more_details(self):
        with self.assertRaisesRegex(
            ValueError, "specify both the new value and which row"
        ):
            generate_sql(
                "edit the id from table employees",
                self.schema,
                None,
                None,
                None,
                llm_config={},
            )

    def test_builds_insert_from_explicit_schema_columns_and_values(self):
        cases = [
            (
                "Insert a row into employees with name = 'Sam', age = 25",
                "INSERT INTO `employees` (`name`, `age`) VALUES ('Sam', 25)",
                {"name": "Sam", "age": 25},
            ),
            (
                "add new row into employees of name=maja pa, department=kisa,salary=200",
                "INSERT INTO `employees` (`name`, `department`, `salary`) VALUES ('maja pa', 'kisa', 200)",
                {"name": "maja pa", "department": "kisa", "salary": 200},
            ),
            (
                "add a row into employees with name = Sam and age = 25",
                "INSERT INTO `employees` (`name`, `age`) VALUES ('Sam', 25)",
                {"name": "Sam", "age": 25},
            ),
        ]
        for prompt, expected_sql, expected_values in cases:
            with self.subTest(prompt=prompt):
                query = generate_sql(prompt, self.schema, None, None, None, llm_config={})
                self.assertEqual(query, expected_sql)
                operation = _parse_generated_write(query, self.schema)
                self.assertEqual(operation["values"], expected_values)

        students_schema = {"students": ["student_id", "name", "age"]}
        student_query = generate_sql(
            'insert into students table with student_id = 1, name = "Alice", age = 20',
            students_schema,
            None,
            None,
            None,
            llm_config={},
        )
        self.assertEqual(
            student_query,
            "INSERT INTO `students` (`student_id`, `name`, `age`) VALUES (1, 'Alice', 20)",
        )
        self.assertEqual(
            _parse_generated_write(student_query, students_schema)["values"],
            {"student_id": 1, "name": "Alice", "age": 20},
        )

        parenthesized_schema = {
            "students": ["student_id", "name", "age", "gender"],
        }
        parenthesized_query = generate_sql(
            'insert new values into the students table of '
            '(student_id=3,name="Charlie",age=30,gender="male")',
            parenthesized_schema,
            None,
            None,
            None,
            llm_config={},
        )
        self.assertEqual(
            parenthesized_query,
            "INSERT INTO `students` (`student_id`, `name`, `age`, `gender`) "
            "VALUES (3, 'Charlie', 30, 'male')",
        )
        self.assertEqual(
            _parse_generated_write(parenthesized_query, parenthesized_schema)["values"],
            {"student_id": 3, "name": "Charlie", "age": 30, "gender": "male"},
        )

    def test_insert_rejects_columns_not_in_the_active_schema(self):
        question = (
            'insert into students table with student_id = 1, name = "Alice", '
            'age = 20, gender = "Female"'
        )
        with self.assertRaisesRegex(ValueError, "Unknown column 'gender'"):
            generate_sql(
                question,
                {"students": ["student_id", "name", "age"]},
                None,
                None,
                None,
                llm_config={},
            )

    def test_spelled_out_number_comparison_generates_numeric_filter(self):
        schema = {
            "employees": ["employee_id", "name", "salary"],
        }
        sql = generate_sql(
            "return the employees whose salary greater than one thousand",
            schema,
            None,
            None,
            None,
            llm_config={},
        )

        self.assertEqual(
            sql,
            "SELECT * FROM `employees` WHERE `salary` > 1000",
        )
        self.assertEqual(_literal("two thousand and twenty-five"), "2025")
        self.assertEqual(_literal("'one thousand'"), "'one thousand'")


class SchemaOperationTests(unittest.TestCase):
    schema = {"employees": ["employee_id", "name", "city"]}

    def test_validates_create_and_alter_table_operations(self):
        cases = [
            (
                "CREATE TABLE students (id INT PRIMARY KEY, name VARCHAR(50) DEFAULT 'Student')",
                "CREATE_TABLE",
                "CREATE TABLE `students` (`id` INT PRIMARY KEY, `name` VARCHAR(50) DEFAULT 'Student')",
            ),
            (
                "ALTER TABLE employees ADD COLUMN grade VARCHAR(10)",
                "ADD_COLUMN",
                "ALTER TABLE `employees` ADD COLUMN `grade` VARCHAR(10)",
            ),
            (
                "ALTER TABLE employees RENAME COLUMN name TO full_name",
                "RENAME_COLUMN",
                "ALTER TABLE `employees` RENAME COLUMN `name` TO `full_name`",
            ),
        ]
        for statement, operation_name, expected_sql in cases:
            with self.subTest(statement=statement):
                operation = _parse_generated_write(statement, self.schema)
                self.assertEqual(operation["operation"], operation_name)
                self.assertEqual(operation["sql"], expected_sql)

    def test_rejects_unknown_columns_and_multi_statement_ddl(self):
        unsafe_statements = [
            "ALTER TABLE employees DROP COLUMN unknown_column",
            "CREATE TABLE students (id INT); DROP TABLE employees",
            "DROP TABLE unknown_table",
        ]
        for statement in unsafe_statements:
            with self.subTest(statement=statement):
                with self.assertRaises(ValueError):
                    _parse_generated_write(statement, self.schema)


class DeleteQueryTests(unittest.TestCase):
    schema = {
        "employees": ["employee_id", "name", "city"],
        "customers": ["customer_id", "name", "city"],
    }

    def test_builds_delete_from_explicit_row_condition(self):
        query = _delete_sql("Delete from employees where employee_id = 42", self.schema)
        self.assertEqual(query, "DELETE FROM `employees` WHERE `employee_id` = 42")

    def test_supports_row_condition_before_table_name(self):
        query = _delete_sql("delete row of id=4 from employees", self.schema)
        self.assertEqual(query, "DELETE FROM `employees` WHERE `employee_id` = 4")

    def test_strips_table_keyword_after_delete_condition(self):
        schema = {"employees": ["id", "name"]}
        for question in (
            "delete row of id=4 from table employees",
            "delete row with id=4 from table employees",
        ):
            with self.subTest(question=question):
                query = generate_sql(question, schema, None, None, None, llm_config={})
                self.assertEqual(query, "DELETE FROM `employees` WHERE `id` = 4")

    def test_resolves_natural_language_id_and_escapes_text(self):
        query = _delete_sql("Remove the employee with ID 42", self.schema)
        self.assertEqual(query, "DELETE FROM `employees` WHERE `employee_id` = 42")

        query = _delete_sql("Delete customer where name is O'Brien", self.schema)
        self.assertEqual(query, "DELETE FROM `customers` WHERE `name` = 'O''Brien'")

    def test_rejects_missing_or_unknown_delete_targets(self):
        with self.assertRaisesRegex(ValueError, "condition"):
            _delete_sql("Delete an employee", self.schema)
        with self.assertRaisesRegex(ValueError, "exists"):
            _delete_sql("Delete orders where order_id = 1", self.schema)

    def test_delete_prompt_does_not_call_untrained_model(self):
        class UnexpectedModel:
            def generate(self, *args, **kwargs):
                del args, kwargs
                raise AssertionError("The model should not generate DELETE SQL.")

        query = generate_sql(
            "Delete employee where employee_id = 42",
            self.schema,
            UnexpectedModel(),
            None,
            None,
            llm_config={},
        )
        self.assertEqual(query, "DELETE FROM `employees` WHERE `employee_id` = 42")


class GenAIGroundingAndRepairTests(unittest.TestCase):
    @patch("model.llm_engine.list_ollama_models", return_value=["llama3.1:latest"])
    @patch.dict("os.environ", {}, clear=True)
    def test_auto_detects_llama31_from_local_ollama(self, _models):
        self.assertEqual(
            detect_llm_config(),
            {
                "provider": "ollama",
                "base_url": "http://127.0.0.1:11434",
                "model": "llama3.1:latest",
            },
        )

    @patch(
        "model.query_generator._generate_with_local_transformer",
        return_value="SELECT * FROM `jeno`",
    )
    def test_local_transformer_cannot_override_explicit_schema_table(self, _generate):
        result = generate_sql_detailed(
            "Show all employees",
            {"employees": ["employee_id", "name"]},
            mode="neural",
            llm_config={},
        )

        self.assertEqual(result["sql"], "SELECT * FROM `employees`")
        self.assertEqual(
            result["engine"],
            "Deterministic Schema Rules (local Transformer correction)",
        )
        _generate.assert_called()

    @patch("model.query_generator._generate_with_local_transformer")
    def test_local_transformer_rejects_table_missing_from_active_schema(self, generate):
        with self.assertRaisesRegex(ValueError, "Requested table 'employees'"):
            generate_sql_detailed(
                "Show all employees",
                {"jeno": ["id"]},
                mode="neural",
                llm_config={},
            )
        generate.assert_not_called()

    def test_grounding_roundtrip_on_unseen_schema(self):
        schema = {"patients": ["patient_id", "name", "ward", "bill_amount"]}
        question = "Show patients where ward = 'ICU' and bill_amount > 25000"
        sql = "SELECT * FROM `patients` WHERE `ward` = 'ICU' AND `bill_amount` > 25000"

        src, tgt, bindings = build_schema_prompt_and_bindings(question, schema, sql=sql)
        self.assertIn("<tbl_0>", src)
        self.assertIn("<str_0>", tgt)
        self.assertIn("<num_0>", tgt)

        reconstructed = reconstruct_sql(tgt, bindings, quote_identifiers=True)
        self.assertEqual(reconstructed, sql)

    def test_grounding_keeps_qualified_columns_table_specific(self):
        schema = {
            "patients": ["patient_id", "name", "ward"],
            "admissions": ["admission_id", "patient_id", "charge"],
        }
        question = "Show patients name and admissions charge"
        sql = (
            "SELECT `patients`.`name`, `admissions`.`charge` FROM `admissions` "
            "INNER JOIN `patients` ON `admissions`.`patient_id` = `patients`.`patient_id`"
        )

        source, target, bindings = build_schema_prompt_and_bindings(
            question,
            schema,
            sql=sql,
        )

        self.assertIn("<col_24>", source)
        self.assertIn("<col_24>", target)
        self.assertEqual(
            reconstruct_sql(target, bindings, quote_identifiers=True),
            sql,
        )

    def test_grounding_handles_plural_columns_prefixes_and_implicit_limits(self):
        schema = {
            "employees": [
                "employee_id", "name", "age", "department", "salary", "city",
            ],
        }
        question = "List names and salaries of employees earning between 45000 and 80000"
        sql = (
            "SELECT `name`, `salary` FROM `employees` "
            "WHERE `salary` BETWEEN 45000 AND 80000"
        )
        source, target, _ = build_schema_prompt_and_bindings(question, schema, sql=sql)
        self.assertNotIn("salaries", source)
        self.assertNotIn("names", source)
        self.assertNotIn("salary", target)
        self.assertNotIn("name", target)

        prefix_source, prefix_target, prefix_bindings = build_schema_prompt_and_bindings(
            "Show employees whose name starts with A",
            schema,
            sql="SELECT * FROM `employees` WHERE `name` LIKE 'A%'",
        )
        prefix_token = prefix_bindings.str_to_token["A%"]
        self.assertIn(prefix_token, prefix_source)
        self.assertIn(prefix_token, prefix_target)

        _, aggregate_target, _ = build_schema_prompt_and_bindings(
            "Which department has the highest maximum salary?",
            schema,
            sql=(
                "SELECT `department`, MAX(`salary`) AS max_salary "
                "FROM `employees` GROUP BY `department` "
                "ORDER BY max_salary DESC LIMIT 1"
            ),
        )
        self.assertIn("LIMIT 1", aggregate_target)
        self.assertNotIn("<num_", aggregate_target)

    def test_grounding_binds_unquoted_update_value(self):
        schema = {"employees": ["id", "name", "department", "salary"]}
        question = "change the department to aids whose id=6"
        sql = "UPDATE `employees` SET `department` = 'aids' WHERE `id` = 6"

        source, target, bindings = build_schema_prompt_and_bindings(
            question,
            schema,
            dialect="mysql",
            sql=sql,
        )

        self.assertIn("<str_0>", source)
        self.assertIn("<str_0>", target)
        self.assertIn("<num_0>", source)
        self.assertIn("<num_0>", target)
        self.assertEqual(
            reconstruct_sql(target, bindings, quote_identifiers=True),
            sql,
        )

    def test_reconstruct_rejects_unresolved_placeholders(self):
        _, _, bindings = build_schema_prompt_and_bindings(
            "Show all employees",
            {"employees": ["employee_id", "name"]},
        )
        with self.assertRaisesRegex(ValueError, "unresolved placeholders"):
            reconstruct_sql("SELECT * FROM <tbl_0> WHERE <col_9> = <num_0>", bindings)

    @patch("model.llm_engine._call_chat_llm")
    def test_llm_self_correction_repairs_invalid_sql(self, mock_call):
        mock_call.side_effect = [
            '{"sql": "SELECT * FROM employees WHERE bogus_col > 10", "explanation": "bad"}',
            '{"sql": "SELECT * FROM `employees` WHERE `salary` > 50000", "explanation": "ok"}',
        ]
        schema = {"employees": ["employee_id", "name", "salary"]}

        def validator(sql_text):
            if "bogus_col" in sql_text:
                raise ValueError("Unknown column: bogus_col")

        sql = generate_sql(
            "Employees earning over 50000",
            schema,
            mode="llm",
            llm_config={"provider": "gemini", "api_key": "fake", "model": "gemini-2.5-flash"},
            validator=validator,
        )
        self.assertEqual(sql, "SELECT * FROM `employees` WHERE `salary` > 50000")
        self.assertEqual(mock_call.call_count, 2)

    def test_sqlite_database_adapter_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "test.db"
            setup_database(db_path=db_file)
            adapter = DatabaseAdapter(backend="sqlite", sqlite_path=db_file)

            schema = adapter.get_schema()
            self.assertIn("employees", schema)
            self.assertIn("orders", schema)

            rich = adapter.format_rich_schema()
            self.assertIn("FOREIGN KEY", rich)

            cols, rows = adapter.execute_query("SELECT name FROM employees WHERE department = 'IT'")
            self.assertEqual(cols, ["name"])
            self.assertGreaterEqual(len(rows), 3)

            op, matched = adapter.preview_generated_write(
                "UPDATE employees SET city = 'Pune' WHERE employee_id = 101",
                schema,
            )
            self.assertEqual(matched, 1)
            affected = adapter.execute_generated_write(op)
            self.assertEqual(affected, 1)

    def test_transformer_beam_decode_shape(self):
        tok = CustomTokenizer()
        tok.build_vocab(["dialect sqlite tables <tbl_0> question show all <tbl_0>", "select * from <tbl_0>"])
        model = Transformer(vocab_size=tok.vocab_size, d_model=32, num_heads=2, num_layers=1, hidden_dim=64)
        src = torch.tensor([tok.encode("show all <tbl_0>")])
        out = model.generate(src, sos_id=2, eos_id=3, max_len=12, beam_size=2)
        self.assertGreaterEqual(out.numel(), 1)


if __name__ == "__main__":
    unittest.main()
