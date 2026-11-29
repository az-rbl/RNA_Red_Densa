import tensorflow as tf
import optuna
from tensorflow.keras.datasets import mnist
import mlflow
import dagshub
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



def objective(trial):
    (x_train, y_train),(x_test, y_test) = mnist.load_data()
    x_train, x_test = x_train / 255.0, x_test / 255.0
    with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}") as child_run:
        model = create_model(trial)
        optimizer = create_optimizer(trial)
        mlflow.log_params(trial.params)
        model.compile(optimizer=optimizer,
                    loss='sparse_categorical_crossentropy',
                        metrics=['accuracy'])
        model.fit(x_train, y_train, epochs=EPOCHS)
        _, accuracy = model.evaluate(x_test, y_test)
        mlflow.log_metrics({"accuracy":accuracy})

        return accuracy


def study_run():
    mlflow.tensorflow.autolog(checkpoint_save_best_only=False)
    with mlflow.start_run(run_name="study") as run:
        # Log the experiment settings
        n_trials = 30
        mlflow.log_param("n_trials", n_trials)
    
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=n_trials)
    
        # Log the best trial and its run ID
        mlflow.log_params(study.best_trial.params)
        mlflow.log_metrics({"best_accuracy": study.best_value})
        if best_run_id := study.best_trial.user_attrs.get("run_id"):
            mlflow.log_param("best_child_run_id", best_run_id)



if __name__ == "__main__":
    dagshub.init(repo_owner='az-rbl', repo_name='my-first-repo', mlflow=True)
    study_run()
