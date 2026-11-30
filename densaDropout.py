import tensorflow as tf
import optuna
from tensorflow.keras.datasets import mnist
import mlflow
import dagshub
EPOCHS = 10
CONFIGS = {
    0: {"regularizer": "l1", "dropout": False},
    1: {"regularizer": "l2", "dropout": False},
    2: {"regularizer": "l1_l2", "dropout": False},
    3: {"regularizer": "none", "dropout": True},
    4: {"regularizer": "l1_l2", "dropout": True},
}
def build_regularizer(name):
    if name == "l1":
        return tf.keras.regularizers.l1(1e-4)
    if name == "l2":
        return tf.keras.regularizers.l2(1e-4)
    if name == "l1_l2":
        return tf.keras.regularizers.l1_l2(1e-4)
    return None

def create_model(trial):
    config_id = trial.suggest_categorical("config_id", [0, 1, 2, 3, 4])
    cfg = CONFIGS[config_id]
    mlflow.log_params({
        "regularizer": cfg["regularizer"],
        "dropout": cfg["dropout"],
    })
    model = tf.keras.Sequential()
    model.add(tf.keras.layers.Flatten())
    model.add(
    tf.keras.layers.Dense(
                    119, 
                    activation='relu',
                    kernel_regularizer=build_regularizer(cfg["regularizer"] )))
    
    if cfg["dropout"]:
        model.add(tf.keras.layers.Dropout(0.3))

    model.add(
    tf.keras.layers.Dense(
                    127, 
                    activation='sigmoid',
                    kernel_regularizer=build_regularizer(cfg["regularizer"] )))
    
    model.add(tf.keras.layers.Dense(10, activation='softmax'))

    return model

def create_optimizer():
    kwargs = {}
    optimizer_selected = "SGD"
    kwargs["learning_rate"] = 0.09216559519123883
    kwargs["momentum"] =0.09835026507206042
    optimizer = getattr(tf.optimizers, optimizer_selected)(**kwargs)    
    return optimizer



def objective(trial):
    (x_train, y_train),(x_test, y_test) = mnist.load_data()
    x_train, x_test = x_train / 255.0, x_test / 255.0
    with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}") as child_run:
        model = create_model(trial)
        optimizer = create_optimizer()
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
    with mlflow.start_run(run_name="study dropout") as run:
        # Log the experiment settings
        search_space = {"config_id": [0, 1, 2, 3, 4]}
        n_trials = len(search_space["config_id"])
        mlflow.log_param("n_trials", n_trials)
  
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.GridSampler(search_space),
        )
        study.optimize(objective, n_trials=n_trials)
    
        # Log the best trial and its run ID
        best_cfg_id = study.best_trial.params["config_id"]
        mlflow.log_params({
            "best_config_id": best_cfg_id,
            "best_regularizer": CONFIGS[best_cfg_id]["regularizer"],
            "best_dropout": CONFIGS[best_cfg_id]["dropout"],
        })
        mlflow.log_metrics({"best_accuracy": study.best_value})
        if best_run_id := study.best_trial.user_attrs.get("run_id"):
            mlflow.log_param("best_child_run_id", best_run_id)



if __name__ == "__main__":
    dagshub.init(repo_owner='az-rbl', repo_name='my-first-repo', mlflow=True)
    study_run()
