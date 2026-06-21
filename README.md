# AKI-PM & AKI-RAM

## System requirements

Our inference code was tested successfully in the following environment:

- **Python**: 3.10.18
- **Key Packages**: vLLM == 0.10.2
- **CUDA**: 12.9
- **Hardware**: 2 × A800 GPUs

## Models

- Our models are hosted on HuggingFace and are available as follows:
  - [AKI-PM](https://huggingface.co/ini/AKILM)
  - [AKI-RAM](https://huggingface.co/ini/AKILM-reason-dpo)
- You can download the model via the repository links provided above. It takes at least 20 minutes to download the model and set up the environment.

## Examples

- In the `Examples` folder, we provide several examples together with the results generated respectively by the prediction model **AKI-PM** and the attribution model **AKI-RAM**.
  - In AKI-PM, an output of ‘A’ denotes a prediction of AKI occurrence, whereas an output of ‘B’ denotes a prediction of non-AKI.
  - In AKI-RAM, the reasoning is derived based on three distinct sections: "Non-Intervenable Risk Factors", "Intervenable Risk Factors", and "Comprehensive Clinical Recommendations".

## Inference

- To reproduce the inference process of AKI-PM and AKI-RAM reported in the paper, please **download our model and run the following Python scripts** in the folder, according to the templates below:

```
python3 AKI_PM_inference.py \
    --model_path your_model_path/AKILM \
    --data_path Examples/AKI-PM/Samples/Samples.json \
    --output_path AKI_PM_Samples_output.json

python3 AKI_RAM_inference.py \
    --model_path your_model_path/AKILM-reason-dpo \
    --data_path Examples/AKI-RAM/Samples/Samples.json \
    --output_path AKI_PM_Samples_output.json
```

- *Remember to replace Samples.json with the example JSON file from the folder, such as 0241400901.json*.
- *Inference takes 1–3 minutes per sample*.
