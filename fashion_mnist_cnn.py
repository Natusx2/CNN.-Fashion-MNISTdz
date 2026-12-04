"""Навчання CNN для класифікації зображень Fashion-MNIST."""

import matplotlib.pyplot as plt
import numpy as np
from tensorflow import keras


SEED = 42
EPOCHS = 5
BATCH_SIZE = 128
VALIDATION_SIZE = 6000


def build_model():
    model = keras.Sequential([
        keras.Input(shape=(28, 28, 1), dtype="uint8"),
        keras.layers.Rescaling(1.0 / 255),
        keras.layers.Conv2D(16, kernel_size=3, padding="same", activation="relu"),
        keras.layers.MaxPooling2D(pool_size=2),
        keras.layers.Conv2D(32, kernel_size=3, padding="same", activation="relu"),
        keras.layers.MaxPooling2D(pool_size=2),
        keras.layers.Flatten(),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dropout(0.25),
        keras.layers.Dense(10, activation="softmax"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )
    return model


def save_history(history):
    epochs = range(1, len(history["loss"]) + 1)
    fig, (accuracy_ax, loss_ax) = plt.subplots(
        1, 2, figsize=(11, 4.5), constrained_layout=True
    )

    for axis, metric, title, ylabel in (
        (accuracy_ax, "accuracy", "Точність за епохами", "Точність"),
        (loss_ax, "loss", "Функція втрат за епохами", "Крос-ентропія"),
    ):
        axis.plot(epochs, history[metric], "o-", color="#245E9D", label="Навчання")
        axis.plot(epochs, history[f"val_{metric}"], "s-", color="#AD560E", label="Валідація")
        axis.set(title=title, xlabel="Епоха", ylabel=ylabel, xticks=list(epochs))
        axis.grid(alpha=0.25)
        axis.legend()

    fig.savefig("fashion_mnist_history.png", dpi=160)
    plt.close(fig)


def main():
    keras.utils.set_random_seed(SEED)
    (images, labels), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()

    # Відокремлюємо валідацію з навчальної частини набору.
    # Тестову вибірку використаємо один раз після навчання.
    indices = np.random.default_rng(SEED).permutation(len(images))
    val_indices = indices[:VALIDATION_SIZE]
    train_indices = indices[VALIDATION_SIZE:]
    x_train, y_train = images[train_indices, ..., np.newaxis], labels[train_indices]
    x_val, y_val = images[val_indices, ..., np.newaxis], labels[val_indices]
    x_test = x_test[..., np.newaxis]

    print(
        f"Зображень для навчання — {len(x_train)}, для валідації — {len(x_val)}, "
        f"для тестування — {len(x_test)}.",
        flush=True,
    )
    model = build_model()
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=2,
    ).history

    test_metrics = model.evaluate(x_test, y_test, batch_size=BATCH_SIZE, verbose=0, return_dict=True)
    print(f"Точність на тестовій вибірці — {test_metrics['accuracy']:.2%}")
    print(f"Функція втрат на тестовій вибірці — {test_metrics['loss']:.4f}")

    save_history(history)
    print("Графіки збережено у fashion_mnist_history.png.")


if __name__ == "__main__":
    main()
