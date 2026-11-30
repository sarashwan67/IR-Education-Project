
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"

pipeline = [
    ("Member 1 - Document Processing", "prepare_documents.py"),
    ("Member 2 - Positional Inverted Index", "positional_index.py"),
    ("Member 3 - TF, DF and IDF", "tf_df_idf.py"),
    ("Member 4 - TF-IDF and Normalization", "tf_idf_normalization.py"),
    ("Member 5 - Phrase and Term Queries and Similarity", "query_processing.py"),
    ("Member 6 - Boolean Queries and Integration", "boolean_queries.py"),
]


def run_project():
    print("\n" + "=" * 65)
    print("       INFORMATION RETRIEVAL - EDUCATION PROJECT")
    print("=" * 65, flush=True)

    for stage_name, script_name in pipeline:
        script_path = SRC_DIR / script_name

        print("\n" + "-" * 65)
        print(f"Running: {stage_name}")
        print(f"Script: {script_name}")
        print("-" * 65, flush=True)

        if not script_path.exists():
            print(f"ERROR: File not found: {script_path}")
            return 1

        try:
            subprocess.run(
                [sys.executable, str(script_path)],
                cwd=BASE_DIR,
                check=True
            )
            print(f"\nSUCCESS: {stage_name} completed.", flush=True)

        except subprocess.CalledProcessError as error:
            print(f"\nFAILED: {stage_name}")
            print(f"Exit code: {error.returncode}")
            print("Project execution stopped.")
            return error.returncode

    print("\n" + "=" * 65)
    print("ALL PROJECT STAGES COMPLETED SUCCESSFULLY!")
    print("=" * 65)
    return 0


if __name__ == "__main__":
    sys.exit(run_project())
