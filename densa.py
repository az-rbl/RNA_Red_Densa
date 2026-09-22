import tensorflow as tf
import optuna
from tensorflow.keras.datasets import mnist

EPOCHS = 10


def create_model(trial):
    n_layers = trial.suggest_int('n_layers', 1, 3)
    model = tf.keras.Sequential()
    model.add(tf.keras.layers.Flatten())
    for i in range(n_layers):
        num_hidden = trial.suggest_int("n_units_l{}".format(i), 4, 128, log=True)
        model.add(
            tf.keras.layers.Dense(
                num_hidden, 
                activation=trial.suggest_categorical(f'activation_{i}', ['relu', 'tanh', 'sigmoid'])  ))
    model.add(tf.keras.layers.Dense(10, activation='softmax'))

    return model

def create_optimizer(trial):
    kwargs = {}
    optimizer_options = ["RMSprop", "SGD"]
    optimizer_selected = trial.suggest_categorical("optimizer", optimizer_options)
    kwargs["learning_rate"] = trial.suggest_float("learning_rate", 1e-5, 1e-1, log=True)
    kwargs["momentum"] = trial.suggest_float("momentum",1e-5, 1e-1, log=True)
    if optimizer_selected == "RMSprop":
        kwargs["weight_decay"] = trial.suggest_float("weight_decay", 0.85, 0.99)
    optimizer = getattr(tf.optimizers, optimizer_selected)(**kwargs)    
    return optimizer

# def learn(model, optimizer, dataset, mode="eval"):
#     if mode =="train":
#         model.compile(optimizer='adam',
#         loss='sparse_categorical_crossentropy',
#         metrics=['accuracy'])
#         model.fit(dataset, epochs=5)
#     if mode == "eval":







def objective(trial):
    (x_train, y_train),(x_test, y_test) = mnist.load_data()
    x_train, x_test = x_train / 255.0, x_test / 255.0
    train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train))
    valid_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test))


    model = create_model(trial)
    optimizer = create_optimizer(trial)
    model.compile(optimizer=optimizer,
                  loss='sparse_categorical_crossentropy',
                    metrics=['accuracy'])
    model.fit(x_train, y_train, epochs=EPOCHS)
    _, accuracy = model.evaluate(x_test, y_test)


    return accuracy


if __name__ == "__main__":
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=100)

    print("Number of finished trials: ", len(study.trials))

    print("Best trial:")
    trial = study.best_trial

    print("  Value: ", trial.value)

    print("  Params: ")
    for key, value in trial.params.items():
        print("    {}: {}".format(key, value))
