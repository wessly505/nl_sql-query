import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from training.generate_dataset import (
    EMPLOYEE_PROMPT_SCHEMA,
    POSITIONAL_INSERT_TRAINING_EXAMPLES,
    TARGETED_EMPLOYEE_EXAMPLES,
    WORKBENCH_EMPLOYEE_EXAMPLES,
    generate_datasets,
)
from training.train import _include_positional_insert_examples, _prepare_canonical_pairs


class TargetedTrainingDataTests(unittest.TestCase):
    def test_positional_student_insert_examples_are_included_without_regeneration(self):
        examples = _include_positional_insert_examples([])
        expected = {
            "insert into students table of values 5,Evangeline,25,female":
                "INSERT INTO `students` (`student_id`, `name`, `age`, `gender`) "
                "VALUES (5, 'Evangeline', 25, 'female')",
        }
        actual = {
            item["question"]: item["sql"]
            for item in examples
            if item["question"] in expected
        }

        self.assertEqual(actual, expected)
        self.assertEqual(len(examples), len(POSITIONAL_INSERT_TRAINING_EXAMPLES))
        self.assertEqual(
            len(_include_positional_insert_examples(examples)),
            len(POSITIONAL_INSERT_TRAINING_EXAMPLES),
        )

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

        generated_pairs = {
            item["question"]: item["sql"]
            for item in examples
            if "sql" in item
        }
        self.assertEqual(
            generated_pairs["Which employees have a salary above 50000"],
            "SELECT * FROM `employees` WHERE `salary` > 50000",
        )

    def test_database_qa_examples_use_a_separate_task_prefix_and_held_out_prompts(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("training.generate_dataset.RAW_DIR", Path(temp_dir)):
                train_path, val_path = generate_datasets()

            with train_path.open(encoding="utf-8") as file:
                train_examples = [json.loads(line) for line in file if line.strip()]
            with val_path.open(encoding="utf-8") as file:
                val_examples = [json.loads(line) for line in file if line.strip()]

        qa_train = [item for item in train_examples if item.get("task") == "database_qa"]
        qa_val = [item for item in val_examples if item.get("task") == "database_qa"]

        self.assertGreaterEqual(len(qa_train), 100)
        self.assertEqual(len(qa_train), len({item["question"] for item in qa_train}))
        self.assertFalse(
            {item["question"] for item in qa_train}
            & {item["question"] for item in qa_val}
        )
        self.assertTrue(all(item["schema"] == {} for item in qa_train + qa_val))

        source, target = _prepare_canonical_pairs(qa_train[:1])[0]
        self.assertTrue(source.startswith("task database_qa question "))
        self.assertEqual(target, qa_train[0]["answer"])


if __name__ == "__main__":
    unittest.main()
