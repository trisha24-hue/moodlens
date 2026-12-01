import argparse
import csv
from pathlib import Path

import numpy as np
import tensorflow as tf


ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "models" / "emotion_model.h5"
DEFAULT_DATASET_PATH = ROOT_DIR / "data" / "fer2013.csv"
DEFAULT_OUTPUT_PATH = ROOT_DIR / "models" / "emotion_model_candidate.h5"
IMAGE_SIZE = 48 * 48
SPLITS = ("Training", "PublicTest", "PrivateTest")


def load_dataset(csv_path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"FER2013 CSV not found: {csv_path}\n"
            "Download FER2013 in CSV format and pass its path with --data."
        )

    images: dict[str, list[np.ndarray]] = {split: [] for split in SPLITS}
    labels: dict[str, list[int]] = {split: [] for split in SPLITS}

    with csv_path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required_columns = {"emotion", "pixels", "Usage"}
        if reader.fieldnames is None or not required_columns.issubset(reader.fieldnames):
            raise ValueError(
                "Expected FER2013 CSV columns: emotion, pixels, Usage."
            )

        for line_number, row in enumerate(reader, start=2):
            split = row["Usage"].strip()
            if split not in images:
                raise ValueError(
                    f"Unexpected Usage value {split!r} on CSV line {line_number}."
                )

            try:
                label = int(row["emotion"])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid emotion label on CSV line {line_number}."
                ) from error
            if not 0 <= label < 7:
                raise ValueError(
                    f"Emotion label must be between 0 and 6 on CSV line {line_number}."
                )

            pixel_values = np.fromstring(row["pixels"], dtype=np.int16, sep=" ")
            if pixel_values.size != IMAGE_SIZE:
                raise ValueError(
                    f"Expected {IMAGE_SIZE} pixel values on CSV line {line_number}; "
                    f"found {pixel_values.size}."
                )
            if np.any((pixel_values < 0) | (pixel_values > 255)):
                raise ValueError(
                    f"Pixel values must be between 0 and 255 on CSV line {line_number}."
                )

            images[split].append(pixel_values.astype(np.uint8).reshape(48, 48, 1))
            labels[split].append(label)

    dataset: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for split in SPLITS:
        if not images[split]:
            raise ValueError(f"No rows found for the {split!r} split.")
        dataset[split] = (
            np.stack(images[split]),
            np.asarray(labels[split], dtype=np.int64),
        )
        print(f"{split}: {len(labels[split]):,} images")
    return dataset


def make_dataset(
    images: np.ndarray,
    labels: np.ndarray,
    *,
    training: bool,
    batch_size: int,
) -> tf.data.Dataset:
    dataset = tf.data.Dataset.from_tensor_slices((images, labels))
    if training:
        dataset = dataset.shuffle(
            min(len(labels), 10_000),
            reshuffle_each_iteration=True,
        )

    def preprocess(image: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        image = tf.cast(image, tf.float32) / 255.0
        if training:
            image = tf.image.random_flip_left_right(image)
        return image, label

    return (
        dataset
        .map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune MoodLens's seven-class model on FER2013."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help=f"FER2013 CSV path (default: {DEFAULT_DATASET_PATH})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Candidate model output path (default: {DEFAULT_OUTPUT_PATH})",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        parser.error("epochs and batch-size must be positive; learning-rate must be greater than zero.")
    if not args.data.is_file():
        parser.error(
            f"FER2013 CSV not found: {args.data}. "
            "Download FER2013 in CSV format and pass its path with --data."
        )

    dataset = load_dataset(args.data)
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    if model.input_shape != (None, 48, 48, 1) or model.output_shape != (None, 7):
        raise ValueError(
            "The existing model must accept 48x48 grayscale images and return 7 classes."
        )

    train_images, train_labels = dataset["Training"]
    validation_images, validation_labels = dataset["PublicTest"]
    test_images, test_labels = dataset["PrivateTest"]
    train_data = make_dataset(
        train_images, train_labels, training=True, batch_size=args.batch_size
    )
    validation_data = make_dataset(
        validation_images,
        validation_labels,
        training=False,
        batch_size=args.batch_size,
    )
    test_data = make_dataset(
        test_images, test_labels, training=False, batch_size=args.batch_size
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )
    print("Existing model on held-out PrivateTest:")
    baseline = model.evaluate(test_data, return_dict=True, verbose=2)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=3,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-7,
        ),
    ]
    model.fit(
        train_data,
        validation_data=validation_data,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.output)
    print(f"Candidate model saved to: {args.output}")
    print("Fine-tuned candidate on held-out PrivateTest:")
    candidate = model.evaluate(test_data, return_dict=True, verbose=2)
    print(
        "PrivateTest accuracy: "
        f"{baseline['accuracy']:.4f} before -> {candidate['accuracy']:.4f} after"
    )
    print("The active models/emotion_model.h5 was not changed.")


if __name__ == "__main__":
    main()
