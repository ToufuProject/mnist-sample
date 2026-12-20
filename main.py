# ほぼ使ってない。
import numpy as np
# データの可視化
import matplotlib.pyplot as plt
# ニューラルネットワークの構築・学習
from tensorflow import keras



(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()



print(x_train.shape)
print(y_train.shape)
print(x_test.shape)
print(y_test.shape)



# 訓練データの1枚目の画像を白黒（グレースケール）で描画する
plt.imshow(x_train[0], cmap="gray")

# 描画した画像を画面に表示する
plt.show()

# 1枚目の画像に対応する正解の数字を表示する
print(y_train[0])




# 画像を並べるための描画領域を横10インチ・縦4インチで作成する
plt.figure(figsize=(10, 4))

# 変数iに0から19までの数値を順番に代入して20回繰り返す
for i in range(20):

    # 描画領域を縦2行・横10列に分割し、画像の表示位置を指定する
    # 表示位置は1から始まるため、iに1を足す
    plt.subplot(2, 10, i + 1)

    # 訓練データからi番目（0始まり）の画像を取り出し、白黒で描画する
    plt.imshow(x_train[i], cmap="gray")

    # 画像の上に、その画像に対応する正解の数字を表示する
    plt.title(y_train[i])

    # 縦軸・横軸の目盛りや枠線を非表示にする
    plt.axis("off")

# 作成した20枚の画像と正解ラベルをまとめて画面に表示する
plt.show()




# 各処理を上から順番につなげてAIモデルを作成する
model = keras.Sequential([

    # 縦28ピクセル、横28ピクセルの画像を受け取る
    # 引数は縦横の順
    keras.Input(shape=(28, 28)),

    # 画素の値を0〜255から0〜1の範囲に変換する
    keras.layers.Rescaling(1 / 255),

    # 28×28の画像を784個の数値に並べ直す
    keras.layers.Flatten(),

    # 128個のニューロンを使って画像の特徴を捉える
    keras.layers.Dense(128, activation="relu"),

    # 0〜9の各数字である確率を計算する
    keras.layers.Dense(10, activation="softmax")
])




model.summary()




model.compile(
    optimizer="adam",                       # 重みの更新方法
    loss="sparse_categorical_crossentropy", # 間違いの大きさの計算方法
    metrics=["accuracy"]                    # 正解率を記録
)





# AIモデルの学習を開始し、学習の記録をhistoryに保存する
history = model.fit(
    x_train,               # 学習用の画像データ
    y_train,               # 画像に対応する正解ラベル
    epochs=5,              # 学習用データ全体を5回繰り返して学習する
    validation_split=0.2   # データの20%を検証用に取り分ける
)





result = model.predict(x_test[:1], verbose=0)

print(result)
print("予測", np.argmax(result))
print("正解", y_test[0])




loss, accuracy = model.evaluate(x_test, y_test)

print("正解率", accuracy)




# 各エポックにおける訓練データの正解率を折れ線グラフで描画する
plt.plot(history.history["accuracy"], label="Train")

# 各エポックにおける検証データの正解率を折れ線グラフで描画する
plt.plot(history.history["val_accuracy"], label="Validation")

# 横軸の名前を「Epoch（学習回数）」にする
plt.xlabel("Epoch")

# 縦軸の名前を「Accuracy（正解率）」にする
plt.ylabel("Accuracy")

# グラフの凡例（TrainとValidation）を表示する
plt.legend()

# グラフに補助線を表示する
plt.grid()

# 作成したグラフを画面に表示する
plt.show()





# 各エポックにおける訓練データの損失を折れ線グラフで描画する
plt.plot(history.history["loss"], label="Train")

# 各エポックにおける検証データの損失を折れ線グラフで描画する
plt.plot(history.history["val_loss"], label="Validation")

# 横軸の名前を「Epoch（学習回数）」にする
plt.xlabel("Epoch")

# 縦軸の名前を「Loss（損失）」にする
plt.ylabel("Loss")

# グラフの凡例（TrainとValidation）を表示する
plt.legend()

# グラフに補助線を表示する
plt.grid()

# 作成したグラフを画面に表示する
plt.show()