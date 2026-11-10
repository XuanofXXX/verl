import os
import re

import datasets

from recipe.entropy.reward_score.entropy_math import extract_boxed_answer


def extract_solution(solution_str):
    solution = re.search("#### (\\-?[0-9\\.\\,]+)", solution_str)
    assert solution is not None
    final_solution = solution.group(0)
    final_solution = final_solution.split("#### ")[1].replace(",", "")
    return final_solution


def has_boxed_content(text):
    box_pattern = re.compile(r"\\boxed?\{.+\}", re.IGNORECASE)
    return bool(box_pattern.search(str(text)))


if __name__ == "__main__":
    # train_dataset = datasets.load_dataset("parquet", data_files='/root/paddlejob/workspace/env_run/output/chenxinzhu_workspace/try_agent/try_verl_project/verl/my_data/dapo-math-17k.parquet', split="train")
    # # dataset = datasets.load_dataset("parquet", data_files='/root/paddlejob/workspace/env_run/output/chenxinzhu_workspace/try_agent/try_verl_project/verl/my_data/aime-2024.parquet', split="train")
    # train_dataset=train_dataset.select(range(20000))

    # data_source_easy = "agentica-org/DeepScaleR-Preview-Dataset"
    data_source = "ck46/hendrycks_math"
    test_source = "Maxwell-Jia/AIME_2024"
    local_dir = "/cfs_shtx5_serving_3/mlp/training/docker/user/hadoop-peisongpa-llm-dolphin/chenxinzhu/math_datasets"

    train_dataset = datasets.load_dataset(data_source)["train"]
    test_dataset = datasets.load_dataset(test_source)["train"]

    instruction_before = "Solve the following math problem step by step. The last line of your response should be in the format of \\boxed{}.\n\n"
    instruction_following = "\n\nRemember to output the final answer in the format of \\boxed{}."

    """
    "content": "Solve the following math problem step by step. The last line of your response should be of the form Answer: $Answer (without quotes) where $Answer is the answer to the problem.\n\nBurrito Bear has a white unit square. She inscribes a circle inside the square and paints it black. She then inscribes a square inside the black circle and paints it white. Burrito repeats this process indefinitely. The total black area can be expressed as $\\frac{a\\pi+b}{c}$. Find $a+b+c$.\n\nRemember to put your answer on its own line after \"Answer:\".",
"role": "user"
}
    """

    # add a row to each data item that represents a unique id
    def make_map_fn_train(split):
        def process_fn(example, idx):
            question_raw = example["problem"]
            # str1='The last line of your response should be of the form Answer: $Answer (without quotes) where $Answer is the answer to the problem.\n\n'
            # assert str1 in question_raw
            # question_raw = question_raw.replace(str1, "The last line of your answer should be in the format of \\boxed{}.\n\n")
            # str2='\n\nRemember to put your answer on its own line after \"Answer:\".'
            # assert str2 in question_raw
            # question_raw = question_raw.replace(str2, instruction_following)
            question = instruction_before + question_raw + instruction_following

            answer_raw = example.pop("solution")
            assert "\\boxed" in answer_raw, f"{answer_raw}"
            solution = extract_boxed_answer(answer_raw)
            if solution is None:
                return None
            # if '117' in solution:
            #     print("$$$$$")
            #     # print(type(solution))
            #     print(question)
            # try:
            #     solution = re.search(r'\\boxed\{((?:[^{}]|{[^{}]*})*)\}', answer_raw).group(1)
            # except Exception as e:
            #     print(answer_raw)
            #     exit()
            print(solution)
            data = {
                "data_source": data_source,
                "prompt": [
                    {
                        "role": "user",
                        "content": question_raw,
                    }
                ],
                "ability": "math",
                "reward_model": {"style": "rule", "ground_truth": solution},
                "extra_info": {
                    "split": split,
                    "index": idx,
                    "answer": solution,
                    "question": question_raw,
                },
            }
            return data

        return process_fn

    def make_map_fn(split):
        def process_fn(example, idx):
            example.pop("ID")
            question_raw = example.pop("Problem")
            question = question_raw + " " + instruction_following

            answer_raw = example.pop("Solution")
            solution = example.pop("Answer")
            data = {
                "data_source": test_source,
                "prompt": [
                    {
                        "role": "user",
                        "content": question,
                    }
                ],
                "ability": "math",
                "reward_model": {"style": "rule", "ground_truth": solution},
                "extra_info": {
                    "split": split,
                    "index": idx,
                    "answer": answer_raw,
                    "question": question_raw,
                },
            }
            return data

        return process_fn

    train_dataset = train_dataset.map(function=make_map_fn_train("train"), with_indices=True)
    test_dataset = test_dataset.map(function=make_map_fn("test"), with_indices=True)

    print(train_dataset[0].keys())
    print(train_dataset[0])
    print(len(train_dataset))
    print(test_dataset[0].keys())
    print(test_dataset[0])
    print(len(test_dataset))

    exit()
    train_dataset.to_parquet(os.path.join(local_dir, "train_hendrycks_math.parquet"))
    test_dataset.to_parquet(os.path.join(local_dir, "test_aime24.parquet"))

    # if hdfs_dir is not None:
    #     makedirs(hdfs_dir)

    #     copy(src=local_dir, dst=hdfs_dir)
