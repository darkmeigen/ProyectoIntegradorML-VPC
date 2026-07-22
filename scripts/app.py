from flask import Flask, render_template, request
import cv2
import os

from extractores import *

app = Flask(__name__)

UPLOAD = "static/uploads"
RESULT = "static/results"

os.makedirs(UPLOAD, exist_ok=True)
os.makedirs(RESULT, exist_ok=True)


@app.route("/")
def inicio():

    return render_template("index.html")


@app.route("/procesar", methods=["POST"])
def procesar():

    archivo = request.files["imagen"]

    metodo = request.form["metodo"]

    ruta = os.path.join(UPLOAD, archivo.filename)

    archivo.save(ruta)

    img = cv2.imread(ruta)

    if metodo == "sift":
        salida, n = sift(img)

    elif metodo == "surf":
        salida, n = surf(img)

    elif metodo == "orb":
        salida, n = orb(img)

    elif metodo == "akaze":
        salida, n = akaze(img)

    else:
        salida, n = brisk(img)

    resultado = os.path.join(RESULT, "resultado.jpg")

    cv2.imwrite(resultado, salida)

    return render_template(
        "index.html",
        original=ruta,
        resultado=resultado,
        puntos=n
    )


if __name__ == "__main__":
    app.run(debug=True)
