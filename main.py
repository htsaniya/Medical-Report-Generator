import argparse
import subprocess

def main():
    parser = argparse.ArgumentParser(description="Chest X-ray Report Generator CLI")
    parser.add_argument("stage", type=str, choices=[
        "enhance", "extract", "distill", "classify", "generate", "evaluate"
    ], help="Pipeline stage to execute")
    
    args = parser.parse_args()
    
    stage_script_map = {
        "enhance": "enhancement/enhance_image.py",
        "extract": "features/extract_features.py",
        "distill": "features/distill_features.py",
        "classify": "classification/predict_tags.py",
        "generate": "generation/generate_report.py",
        "evaluate": "evaluation/evaluate_report.py"
    }

    script = stage_script_map[args.stage]
    subprocess.run(["python", script])

if __name__ == "__main__":
    main()
