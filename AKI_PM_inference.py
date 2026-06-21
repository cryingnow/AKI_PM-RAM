import json
from vllm import LLM, SamplingParams

def load_json(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        data = json.load(file)
        return data


def save_json(file_path, json_data):
    with open(file_path, 'w', encoding='utf-8') as file:
        json.dump(json_data, file, ensure_ascii=False, indent=2)
        print(f"Save json file in path: {file_path}.")

def verbalizer(s):
    for char in s:
        if char in 'AB':
            return char
    return -1

def metric_cls(args):
    # 1. Load Model
    vllm_model = LLM(
        model=args.model_path, 
        gpu_memory_utilization=0.8, 
        tensor_parallel_size=2, 
        max_model_len=32768,
        max_num_seqs=32,
        block_size=32
    )
    sampling_params = SamplingParams(
        temperature=0,
        max_tokens=8192              
    )

    # 2. Read data and generate output.
    test_data = load_json(args.data_path)
    final_result = []

    for data in test_data:
        name = data.get('name', '')
        instruction = data.get('instruction', '')
        input_text = data.get('input', '')

        outputs = vllm_model.generate([instruction], sampling_params)
        output = verbalizer(outputs[0].outputs[0].text.strip()) if outputs and outputs[0].outputs else ""

        result = {
                'name': name,
                'instruction': instruction,
                'input': input_text,
                'output': output,
                }
        final_result.append(result)
    
    save_json(args.output_path, final_result)


if __name__ == '__main__':
    """
    python3 AKI_PM_inference.py \
    --model_path your_model_path/AKILM \
    --data_path Examples/AKI-PM/Samples/Samples.json \
    --output_path AKI_PM_Samples_output.json
    """

    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--output_path", type=str, default=None)
    args = parser.parse_args()

    metric_cls(args)
