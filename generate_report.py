# generation/generate_report.py
import os
import json
import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel
from tqdm import tqdm


def load_tags(tag_path):
    with open(tag_path, 'r') as f:
        return json.load(f)


def load_features(feature_path):
    return torch.load(feature_path)


def generate_text(model, tokenizer, prompt, max_length=128):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_length=max_length, do_sample=True, top_k=50, top_p=0.95)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


def hierarchical_generate(model, tokenizer, visual_features, tags):
    device = model.device
    tag_str = ", ".join(tags)
    prompt_impression = f"Tags: {tag_str}\nImpression:"
    impression = generate_text(model, tokenizer, prompt_impression)

    prompt_findings = f"Tags: {tag_str}\nImpression: {impression}\nFindings:"
    findings = generate_text(model, tokenizer, prompt_findings)

    return {
        "tags": tags,
        "impression": impression.strip(),
        "findings": findings.strip()
    }


def generate_reports(feature_folder, tag_folder, output_folder, model_name_or_path="gpt2"):
    os.makedirs(output_folder, exist_ok=True)
    tokenizer = GPT2Tokenizer.from_pretrained(model_name_or_path)
    model = GPT2LMHeadModel.from_pretrained(model_name_or_path).cuda()
    model.eval()

    feature_files = sorted(os.listdir(feature_folder))
    for fname in tqdm(feature_files, desc="Generating reports"):
        fpath = os.path.join(feature_folder, fname)
        tpath = os.path.join(tag_folder, fname.replace(".pt", ".json"))

        if not os.path.exists(tpath):
            continue

        features = load_features(fpath)
        tags = load_tags(tpath)

        result = hierarchical_generate(model, tokenizer, features, tags)

        with open(os.path.join(output_folder, fname.replace(".pt", ".json")), 'w') as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--features', default='data/features', help='Folder with fused image features')
    parser.add_argument('--tags', default='data/predicted_tags', help='Folder with predicted tag JSONs')
    parser.add_argument('--output', default='data/generated_reports', help='Folder to save reports')
    parser.add_argument('--model', default='gpt2', help='Path or name of GPT2 model')
    args = parser.parse_args()

    generate_reports(args.features, args.tags, args.output, args.model)
