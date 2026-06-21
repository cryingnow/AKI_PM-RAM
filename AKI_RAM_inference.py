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

def format_text(text):
    text = text.strip().replace('  ', ' ').replace('#', '').replace('\n ', '\n').replace(' \n', '\n').replace('\n\n', '\n').replace('\n-', '\n -')
    start_word = '【'
    start_index = text.find(start_word)
    if start_index < 0:
        return ''
    text = text[start_index:]
    result = []
    exist = []
    lines = text.split('\n')
    for line in lines:
        line = line.strip()
        if line.startswith('【') and '】' in line:
            title_end = line.find('】')
            clean_title = line[:title_end+1]
            exist.append(clean_title)
            result.append(clean_title)
        elif line.startswith('-'):
            result.append(line)
        else:
            break
    return '\n'.join(result)

def metric_cls(args):
    # 1. Load 
    vllm_model = LLM(
            model=args.model_path,
            gpu_memory_utilization=0.9,
            tensor_parallel_size=2,
            max_model_len=32768
        )
        
    sampling_params = SamplingParams(
            temperature=0.3,
            repetition_penalty=1.2,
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
        raw_output = outputs[0].outputs[0].text if outputs and outputs[0].outputs else ""
        output = format_text(raw_output)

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
    python3 AKI_RAM_inference.py \
    --model_path your_model_path/AKILM-reason-dpo \
    --data_path Examples/AKI-RAM/Samples/Samples.json \
    --output_path AKI_RAM_Samples_output.json
    """

    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--output_path", type=str, default=None)
    args = parser.parse_args()

    metric_cls(args)
