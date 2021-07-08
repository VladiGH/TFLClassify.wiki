# Find Doggie - Manual técnico
Para el presente proyecto de Machine Learning con la subrama _**clasificador estadística de imagenes**_, que se diferencia a la categoría de **detección de objetos** ya que el _**clasificador de imagenes**_, asigna un porcentaje dentro de una categoría específica, como en nuestro caso, razas de perros; Mientras que la **detección de objetos** solo trata de identificar en el sentido general el objeto, por ejemplo, diferencia si es un perro o un gato.  
Se ha entrenado un modelo localmente utilizando la librería Tensorflow, específicamente TensorFlow Lite

# Indice
1. [Teoría](https://github.com/VladiGH/TFLClassify/wiki/Manual-t%C3%A9cnico#indice)  
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; 1.0 [Clasificación de imágenes](https://github.com/VladiGH/TFLClassify/wiki/Manual-t%C3%A9cnico#10-clasificaci%C3%B3n-de-imagenes)  
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; 1.1 [Acerca de Tensorflow Lite](https://github.com/VladiGH/TFLClassify/wiki/Manual-t%C3%A9cnico#11-acerca-de-tensorflow-lite)  
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; 1.2 [Aprendizaje _en perimetro_](https://github.com/VladiGH/TFLClassify/wiki/Manual-t%C3%A9cnico#12-aprendizaje-en-perimetro)  
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; 1.2.1 [Ventajas de aprendizaje _en perimetro_](https://github.com/VladiGH/TFLClassify/wiki/Manual-t%C3%A9cnico#121-ventajas-de-aprendizaje-en-perimetro)  
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; 1.3 [Limitaciones de TensorFlow Lite](https://github.com/VladiGH/TFLClassify/wiki/Manual-t%C3%A9cnico#13-limitaciones-de-tensorflow-lite)
2. [Dependencias y requisitos](https://github.com/VladiGH/TFLClassify/wiki/Manual-t%C3%A9cnico#2-dependencias-y-requisitos)  
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; 2.1 [Requisitos de Hardware](https://github.com/VladiGH/TFLClassify/wiki/Manual-t%C3%A9cnico#21-requisitos-de-hardware)  
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; 2.2 [Requisitos de Sofware](https://github.com/VladiGH/TFLClassify/wiki/Manual-t%C3%A9cnico#22-requisitos-de-software)  
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; 2.3 [Librerias de python](https://github.com/VladiGH/TFLClassify/wiki/Manual-t%C3%A9cnico#23-librerias-de-python)  
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; 2.4 [Dependencias en el archivo _.py_](https://github.com/VladiGH/TFLClassify/wiki/Manual-t%C3%A9cnico#24-dependencias-en-el-archivo-py)  
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; 2.5 [Dependencias en proyecto Android](https://github.com/VladiGH/TFLClassify/wiki/Manual-t%C3%A9cnico#25-dependencias-en-proyecto-android)  
3. [Implementación](https://github.com/VladiGH/TFLClassify/wiki/Manual-t%C3%A9cnico#3-implementaci%C3%B3n)  
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; 3.1 [Creación del modelo en python](https://github.com/VladiGH/TFLClassify/wiki/Manual-t%C3%A9cnico#31-creaci%C3%B3n-del-modelo-en-python)  
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; 3.2 [Utilización del modelo en aplicación móvil](https://github.com/VladiGH/TFLClassify/wiki/Manual-t%C3%A9cnico#32-utilizaci%C3%B3n-del-modelo-en-aplicaci%C3%B3n-m%C3%B3vil)  
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; 3.2.1 [Inicializar el modelo](https://github.com/VladiGH/TFLClassify/wiki/Manual-t%C3%A9cnico#321-inicializar-el-modelo)  
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; 3.2.2 [Función *analyze*](https://github.com/VladiGH/TFLClassify/wiki/Manual-t%C3%A9cnico#322-funcion-analyze)  

## 1. Teoría  
### 1.0 Clasificación de imagenes  
La clasificación de imágenes es un problema de aprendizaje supervisado: define un conjunto de clases objetivo (objetos para identificarlos en imágenes) y entrena un modelo para reconocer esas clases mediante fotos de ejemplo etiquetadas. Los primeros modelos con visión computarizada alimentaban el modelo con datos de píxeles sin procesar. Sin embargo, como se muestra en la Figura 2, los datos de píxeles sin procesar por sí solos no proporcionan una representación lo suficientemente estable como para abarcar las innumerables variaciones de un objeto cuando se lo captura en una imagen. La posición del objeto, el fondo detrás de este, la luz ambiente, y el ángulo y el foco de la cámara pueden producir fluctuaciones en los datos de píxeles sin procesar; estas diferencias son lo suficientemente significativas como para no poder corregirse calculando promedios ponderados de los valores RGB de los píxeles.  

![Gatos supervisados](https://developers.google.com/machine-learning/practica/image-classification/images/cat_variation.png?hl=es-419)  
**A la izquierda:** Los gatos pueden capturarse en una foto en diversas poses, con diferentes escenarios y condiciones de luz.  
**A la derecha:** El promedio de los datos de los píxeles para calcular esta variación no produce información significativa.

Para modelar objetos de una manera más flexible, la visión computarizada clásica agregó nuevos atributos a partir de los datos de píxeles, como histogramas de color, texturas y formas. Lo negativo de este enfoque era que programar la función resultaba muy engorroso, dado que había que retocar muchas entradas. Para un clasificador de gatos, perros o cualquier otro animal o entidad, ¿qué colores eran los más relevantes? ¿Qué tan flexibles debían ser las definiciones de las formas? Como los atributos debían ajustarse con tanta precisión, crear modelos complejos era todo un desafío y los resultados no tenían la exactitud necesaria.


### 1.1 Acerca de TensorFlow Lite
TensorFlow Lite es un conjunto de herramientas para ayudar a los desarrolladores a ejecutar modelos de TensorFlow en dispositivos incorporados, móviles o de IoT. Permite la inferencia de aprendizaje automático en dispositivos con una latencia baja y un tamaño de objeto binario pequeño.
### 1.2 Aprendizaje _en perimetro_
TensorFlow Lite se diseñó para facilitar el aprendizaje automático en dispositivos que están "en el perímetro" de la red, y así, no tener que de enviar o recibir datos mediante un servidor. Es decir **no existe un servidor** al cual se le envian las imagenes sino que todo el modelo está instalado en cada dispositivo
### 1.2.1 Ventajas de aprendizaje _en perimetro_
* Latencia: no hay ida y vuelta con un servidor.
* Privacidad: no es necesario que los datos salgan del dispositivo.
* Conectividad: no se requiere una conexión a Internet.
* Consumo de energía: las conexiones de red requieren mucha energía.
### 1.3 Limitaciones de Tensorflow Lite
Se espera que TensorFlow Lite incluya inferencia de alto rendimiento en dispositivos para cualquier modelo de TensorFlow. Sin embargo, actualmente, el intérprete de TensorFlow Lite es compatible con un subconjunto limitado de operadores de TensorFlow que se optimizaron para usarse en dispositivos. Esto significa que algunos modelos requieren pasos adicionales para trabajar con TensorFlow Lite.

## 2. Dependencias y requisitos
### 2.1 Requisitos de Hardware
Para entrenar un modelo de TensorFlow así como también TensorFlow lite, se necesita el uso de poder computacional más alla del que nos puede ofrecer un CPU, se necesita de una unidad de procesamiento gráfico o GPU abreviado. Afortunadamente en el equipo se tiene dos tarjetas de video NVIDIA® 1660 Super y RTX 3070 que trabajaron en paralelo para producir el modelo después de unas cuantas horas
Actualmente se admiten los siguientes dispositivos habilitados para GPU:
Tarjeta GPU NVIDIA® con arquitecturas CUDA® 3.5, 5.0, 6.0, 7.0, 7.5, 8.0 y versiones posteriores. [Lista Gpus compatibles](https://developer.nvidia.com/cuda-gpus)
### 2.2 Requisitos de Software
Se debe instalar el siguiente software NVIDIA® en el sistema:
Controladores de GPU de NVIDIA®: 
* [CUDA® 11.0 requiere la versión 450.x o posterior. ](https://www.nvidia.com/drivers) 
* [Kit de herramientas CUDA®:](https://developer.nvidia.com/cuda-toolkit-archive) TensorFlow es compatible con CUDA® 11 (TensorFlow >= 2.4.0)  
* [CUPTI](http://docs.nvidia.com/cuda/cupti/) incluye el kit de herramientas CUDA®.  
* [SDK de cuDNN](https://developer.nvidia.com/cudnn) 8.0.4 (versiones de cuDNN).  
* (Opcional) [Tensor RT](https://docs.nvidia.com/deeplearning/sdk/tensorrt-install-guide/index.html) para mejorar la latencia y la capacidad de procesamiento para la inferencia en algunos modelos.  
### 2.3 Librerias de python
Se utlizó Windows 10 y se hizo uso del manejador de paquetes _**pip**_, instalándose las siguientes dependencias:
`pip install tflite-model-maker`
`pip install numpy`
`pip install tensorflow`
`pip install matplotlib`
### 2.4 Dependencias en el archivo _.py_  
En la cabecera del proyecto se necesitan las siguientes dependencias
```python
import os
import numpy as np
from tensorflow.python.client import device_lib 
from tflite_model_maker import model_spec
from tflite_model_maker import image_classifier
from tflite_model_maker.config import ExportFormat
from tflite_model_maker.config import QuantizationConfig
from tflite_model_maker.image_classifier import DataLoader
import matplotlib.pyplot as plt
```
### 2.5 Dependencias en proyecto Android
En la aplicación mobil se importaran las siguientes librerias
```kotlin
import org.tensorflow.lite.examples.classification.activities.RazaActivity
import org.tensorflow.lite.examples.classification.ml.DogoModel
import org.tensorflow.lite.examples.classification.ui.RecognitionAdapter
import org.tensorflow.lite.examples.classification.util.YuvToRgbConverter
import org.tensorflow.lite.examples.classification.viewmodel.Recognition
import org.tensorflow.lite.examples.classification.viewmodel.RecognitionListViewModel
import org.tensorflow.lite.gpu.CompatibilityList
import org.tensorflow.lite.support.image.TensorImage
import org.tensorflow.lite.support.model.Model
```
Y en el graddle de la aplicación del proyecto se deben importar
```gradle
implementation 'org.tensorflow:tensorflow-lite-support:0.1.0-rc1'
implementation 'org.tensorflow:tensorflow-lite-gpu:2.3.0'
implementation 'org.tensorflow:tensorflow-lite-metadata:0.1.0-rc1'
```
O una versión superior en su defecto
## 3. Implementación
### 3.1 Creación del modelo en python  
Primeramente debe existir una carpeta llamada "Images" que contenga dentro mas carpetas de razas de perros y cada una de estas carpetas debe contener varias imagenes .jpg.
Lo recomendable para entrenar el modelo es aproximadamente 150 imágenes o más por **cada raza**
Como se especifica en el readme principal del proyecto la base de imagenes utilizada para nuestro caso fue [Standford dog data set]( http://vision.stanford.edu/aditya86/ImageNetDogs/)
```python
data = DataLoader.from_folder("Images")
train_data, test_data = data.split(0.9)
```
Luego se accede al metodo `create` de la libreria importada `tflite_model_maker.image_classifier` y se pasa como parametros el numero de *epochs* en nuestro caso lo entranamos con 69 epochs.
```python
model = image_classifier.create(train_data, epochs=69)
```
Finalmente se ejecuta el proceso con los parametros pasados y se especifiica que a este nivel se creara el archivo .tflite
```python
loss, accuracy = model.evaluate(test_data)
model.export(export_dir='.')
```
Después de un lapso de tiempo considerable, tenemos como resultado en el folder actual nuestro archivo .tflite que será utilizado en el proyecto de la aplicación móvil 

### 3.2 Utilización del modelo en aplicación móvil
El resultado del archivo que se obtuvo en python, se copiará dentro de una carpeta del proyecto de la aplicación de Android, dentro de la carpeta `main` del proyecto 
Además es importante decir que se trabajó el proyecto en Kotlin con la versión `1.3.72`, con la versión del `SDK de android 30` y bajo la `maquina virtual de java 1.8`
### 3.2.1 Inicializar el modelo  
Se inicializa el modelo por medio de instanciarlo en un objeto 
```kotlin
 private val dogoModel: DogoModel by lazy {
            val compatList = CompatibilityList()

            val options = if (compatList.isDelegateSupportedOnThisDevice) {
                Log.d(TAG, "This device is GPU Compatible ")
                Model.Options.Builder().setDevice(Model.Device.GPU).build()
            } else {
                Log.d(TAG, "This device is GPU Incompatible ")
                Model.Options.Builder().setNumThreads(4).build()
            }
            DogoModel.newInstance(ctx, options)
}
```
### 3.2.2 Funcion *Analyze*
Se crea una funcion que se le delega la funcion de analizar una imagen, recibe como parametro la imagen, la cual en nuestro proyecto viene de la camara del dispositivo en tiempo real
```kotlin
override fun analyze(imageProxy: ImageProxy) {

            val items = mutableListOf<Recognition>()
            //1
            val tfImage = TensorImage.fromBitmap(toBitmap(imageProxy))
            //2
            val outputs = dogoModel.process(tfImage)
                .probabilityAsCategoryList.apply {
                    sortByDescending { it.score }
                }.take(3)
            //3
            for (output in outputs) {
                if (output.score > 0.5) {
                    val intent = Intent(ctx, RazaActivity::class.java)
                    intent.putExtra("raza", output.label)
                    intent.putExtra("score", output.score)
                    ctx.startActivity(intent)
                }
                items.add(Recognition(output.label, output.score))
            }

            listener(items.toList())
            imageProxy.close()
}
```
1. Se *parsea* la imagen de la camara, al tipo de dato de imagen de *TensorFlow*
2. Se procesa la imagen con nuestro modelo, se ordena por orden descendiente la probabilidad de cada raza, y se filtran los primeros 3 para 
 mostrarlos en pantalla 
3. Si una raza llegase a obtener más del 50% de confiabilidad, se concluirá que esa raza es la del perro en cuestión y se iniciará la actividad *RazaActivity* con la raza detectada