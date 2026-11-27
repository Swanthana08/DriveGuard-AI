"""One command to prepare data, train both models and evaluate them.

    python train_models.py

Useful options:
    --max-train-per-class 3000   images per class used for training
    --epochs-custom 15  --epochs-mobilenet 8
    --fine-tune                  also fine-tune MobileNetV2's top layers (slower)
    --rebuild-data               rebuild the .npz even if it already exists
"""
import argparse

from config import settings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-train-per-class", type=int, default=settings.MAX_TRAIN_PER_CLASS)
    ap.add_argument("--max-eval-per-class", type=int, default=settings.MAX_EVAL_PER_CLASS)
    ap.add_argument("--epochs-custom", type=int, default=settings.EPOCHS_CUSTOM)
    ap.add_argument("--epochs-mobilenet", type=int, default=settings.EPOCHS_MOBILENET)
    ap.add_argument("--batch-size", type=int, default=settings.BATCH_SIZE)
    ap.add_argument("--fine-tune", action="store_true")
    ap.add_argument("--rebuild-data", action="store_true")
    ap.add_argument("--skip-mobilenet", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true", help="debug only")
    a = ap.parse_args()

    settings.ensure_directories()
    from src import preprocessing, custom_cnn, mobilenet_model, evaluation

    if a.rebuild_data or not settings.EYE_NPZ_PATH.exists():
        print("== Step 1/4: preparing dataset ==")
        summary = preprocessing.build_dataset(a.max_train_per_class, a.max_eval_per_class)
        preprocessing.save_exploration_plots()
        print(summary)
    else:
        print("== Step 1/4: using existing", settings.EYE_NPZ_PATH.name, "(use --rebuild-data to redo) ==")

    data = preprocessing.load_eye_arrays()
    print("== Step 2/4: training custom CNN ==")
    custom_cnn.train_custom_cnn(a.epochs_custom, a.batch_size, data)
    if not a.skip_mobilenet:
        print("== Step 3/4: training MobileNetV2 ==")
        mobilenet_model.train_mobilenet(a.epochs_mobilenet, a.batch_size, a.fine_tune,
                                        None if a.no_pretrained else "imagenet", data)
    print("== Step 4/4: evaluating on the test split ==")
    evaluation.main()
    print("\nDone. Next:  streamlit run app.py")


if __name__ == "__main__":
    main()
