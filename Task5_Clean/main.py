import argparse
from classification_project import main as run_pipeline, clean_text, predict_new_complaint

__all__ = ["clean_text", "predict_new_complaint", "run_pipeline"]


def parse_args():
    parser = argparse.ArgumentParser(description='Run the consumer complaint classification pipeline')
    parser.add_argument('--csv', '-c', default=None, help='Path to consumer_complaints.csv (default: data/consumer_complaints.csv)')
    parser.add_argument('--sample', action='store_true', help='Run pipeline on bundled small sample CSV for a quick demo')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    if args.sample:
        csv_path = 'data/sample_complaints.csv'
    else:
        csv_path = args.csv if args.csv else 'data/consumer_complaints.csv'

    run_pipeline(csv_path)
