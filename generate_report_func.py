import os
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import GPT2Tokenizer, GPT2LMHeadModel
from PIL import Image
import numpy as np
from tqdm import tqdm
from vit_pytorch import ViT
from torchvision import transforms

class ReportGenDataset(Dataset):
    def __init__(self, image_dir, tag_path, transform):
        self.image_paths = sorted([os.path.join(image_dir, f) for f in os.listdir(image_dir) if f.endswith('.png')])
        self.tags = np.load(tag_path)  # shape: (N, 180)
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert('RGB')
        return self.transform(img), torch.tensor(self.tags[idx], dtype=torch.float32), os.path.basename(self.image_paths[idx])

class ReportGenerator(torch.nn.Module):
    def __init__(self, vit_config, gpt2_model='gpt2'):
        super().__init__()
        self.vit = ViT(**vit_config)
        self.linear = torch.nn.Linear(vit_config['num_classes'] + 180, 768)  # concatenate image+tag embeddings
        self.gpt2 = GPT2LMHeadModel.from_pretrained(gpt2_model)

    def forward(self, image_feat, tags, input_ids, attention_mask):
        visual = self.vit(image_feat)
        context_vec = torch.cat([visual, tags], dim=1)
        cond_embed = self.linear(context_vec).unsqueeze(1)  # (B, 1, 768)

        inputs_embeds = self.gpt2.transformer.wte(input_ids)
        inputs_embeds = torch.cat([cond_embed, inputs_embeds], dim=1)

        extended_attention_mask = torch.cat([
            torch.ones((attention_mask.shape[0], 1), device=attention_mask.device),
            attention_mask
        ], dim=1)

        output = self.gpt2(inputs_embeds=inputs_embeds, attention_mask=extended_attention_mask)
        return output.logits

def generate(model, tokenizer, dataloader, device, max_len=100):
    model.eval()
    outputs = {}
    with torch.no_grad():
        for images, tags, filenames in tqdm(dataloader, desc="Generating reports"):
            images, tags = images.to(device), tags.to(device)
            input_ids = torch.tensor([[tokenizer.bos_token_id]] * images.size(0)).to(device)
            attention_mask = torch.ones_like(input_ids).to(device)
            generated = input_ids

            for _ in range(max_len):
                logits = model(images, tags, generated, attention_mask)
                next_token = torch.argmax(logits[:, -1, :], dim=-1).unsqueeze(-1)
                generated = torch.cat((generated, next_token), dim=1)
                attention_mask = torch.cat((attention_mask, torch.ones_like(next_token)), dim=1)

                if torch.all(next_token.squeeze() == tokenizer.eos_token_id):
                    break

            texts = tokenizer.batch_decode(generated[:, 1:], skip_special_tokens=True)
            for fname, text in zip(filenames, texts):
                outputs[fname] = text
    return outputs

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_dir', default='data/enhanced')
    parser.add_argument('--tag_path', default='data/predicted_tags.npy')
    parser.add_argument('--output_path', default='data/generated_reports.json')
    parser.add_argument('--gpt2_model', default='gpt2')
    args = parser.parse_args()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    dataset = ReportGenDataset(args.image_dir, args.tag_path, transform)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vit_config = {
        'image_size': 224,
        'patch_size': 16,
        'num_classes': 512,
        'dim': 512,
        'depth': 6,
        'heads': 8,
        'mlp_dim': 1024
    }

    tokenizer = GPT2Tokenizer.from_pretrained(args.gpt2_model)
    tokenizer.pad_token = tokenizer.eos_token  # make sure padding works

    model = ReportGenerator(vit_config, gpt2_model=args.gpt2_model).to(device)
    model.load_state_dict(torch.load('checkpoints/vit_gpt2_reportgen.pth', map_location=device))

    outputs = generate(model, tokenizer, dataloader, device)

    import json
    with open(args.output_path, 'w') as f:
        json.dump(outputs, f, indent=2)

    print(f"Generated reports saved to {args.output_path}")

if __name__ == '__main__':
    main()
