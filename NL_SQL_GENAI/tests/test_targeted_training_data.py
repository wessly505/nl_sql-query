import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from training.generate_dataset import (
    EMPLOYEE_PROMPT_SCHEMA,
    TARGETED_EMPLOYEE_EXAMPLES,
    WORKBENCH_EMPLOYEE_EXAMPLES,
    generate_datasets,
)


class TargetedTrainingDataTests(unittest.TestCase):
    def test_workbench_employee_examples_are_preserved_with_their_schema(self):
        expected = {
            item["question"]: item
            for item in WORKBENCH_EMPLOYEE_EXAMPLES
        }
        self.assertEqual(len(expected), 47)

        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("training.generate_dataset.RAW_DIR", Path(temp_dir)):
                train_path, _ = generate_datasets()

            with train_path.open(encoding="utf-8") as file:
                examples = [json.loads(line) for line in file if line.strip()]

        actual = {
            item["question"]: item
            for item in examples
            if item["question"] in expected
        }
        self.assertEqual(actual, expected)

    def test_employee_prompt_examples_are_in_regenerated_training_data(self):
        expected = {
            "Show employees with a salary greater than 60000":
                "SELECT * FROM `employees` WHERE `salary` > 60000",
            "Find all employees in the Engineering department":
                "SELECT * FROM `employees` WHERE `department` = 'Engineering'",
            "List names and salaries of employees earning between 45000 and 80000":
                "SELECT `name`, `salary` FROM `employees` WHERE `salary` BETWEEN 45000 AND 80000",
            "Show employees whose name starts with A":
                "SELECT * FROM `employees` WHERE `name` LIKE 'A%'",
            "Show the top 5 highest-paid employees":
                "SELECT * FROM `employees` ORDER BY `salary` DESC LIMIT 5",
            "List all employees ordered by salary from lowest to highest":
                "SELECT * FROM `employees` ORDER BY `salary` ASC",
            "Sort employees alphabetically by name":
                "SELECT * FROM `employees` ORDER BY `name` ASC",
            "What is the average salary of all employees?":
                "SELECT AVG(`salary`) AS average_salary FROM `employees`",
            "Find the total salary payout for each department":
                "SELECT `department`, SUM(`salary`) AS total_salary FROM `employees` GROUP BY `department`",
            "Count how many employees work in each department":
                "SELECT `department`, COUNT(*) AS employee_count FROM `employees` GROUP BY `department`",
            "Which department has the highest maximum salary?":
                "SELECT `department`, MAX(`salary`) AS max_salary FROM `employees` GROUP BY `department` ORDER BY max_salary DESC LIMIT 1",
            "Show departments that have more than 3 employees":
                "SELECT `department`, COUNT(*) AS employee_count FROM `employees` GROUP BY `department` HAVING COUNT(*) > 3",
            "List all unique departments":
                "SELECT DISTINCT `department` FROM `employees`",
            "Find the salary and department of the employee with id 5":
                "SELECT `salary`, `department` FROM `employees` WHERE `employee_id` = 5",
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("training.generate_dataset.RAW_DIR", Path(temp_dir)):
                train_path, _ = generate_datasets()

            with train_path.open(encoding="utf-8") as file:
                examples = [json.loads(line) for line in file if line.strip()]

        actual = {
            item["question"]: item["sql"]
            for item in examples
            if (
                item["question"] in expected
                and item["schema"] == EMPLOYEE_PROMPT_SCHEMA
            )
        }
        self.assertEqual(actual, expected)
        self.assertEqual(len(TARGETED_EMPLOYEE_EXAMPLES), len(expected))

    def test_salary_threshold_query_is_in_regenerated_training_data(self):
        question = "give the employees whose salary exceeds 750"
        expected_sql = "SELECT * FROM `employees` WHERE `salary` > 750"

        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("training.generate_dataset.RAW_DIR", Path(temp_dir)):
                train_path, _ = generate_datasets()

            with train_path.open(encoding="utf-8") as file:
                examples = [json.loads(line) for line in file if line.strip()]

        matching = [item for item in examples if item["question"] == question]
        self.assertEqual(len(matching), 1)
        self.assertEqual(matching[0]["sql"], expected_sql)

        generated_pairs = {item["question"]: item["sql"] for item in examples}
        self.assertEqual(
            generated_pairs["Which employees have a salary above 50000"],
            "SELECT * FROM `employees` WHERE `salary` > 50000",
        )


if __name__ == "__main__":
    unittest.main()
