Para el presente proyecto de Machine Learning con la subrama clasificador de estadística, se ha entrenado un modelo localmente utilizando la librería Tensorflow, específicamente TensorFlow Lite

# Indice
1. [Teoría](https://github.com/VladiGH/TFLClassify/wiki/Manual-t%C3%A9cnico#indice)  
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; 1.1 Acerca de Tensorflow Lite   
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; 1.2 Aprendizaje _en perimetro_  
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; 1.2.1 Ventajas de aprendizaje _en perimetro_
2. Dependencias
3. Implementación

## Teoría  
### 1.1 Acerca de TensorFlow Lite
TensorFlow Lite es un conjunto de herramientas para ayudar a los desarrolladores a ejecutar modelos de TensorFlow en dispositivos incorporados, móviles o de IoT. Permite la inferencia de aprendizaje automático en dispositivos con una latencia baja y un tamaño de objeto binario pequeño.
### 1.2 Aprendizaje _en perimetro_
TensorFlow Lite se diseñó para facilitar el aprendizaje automático en dispositivos que están "en el perímetro" de la red, y así, no tener que de enviar o recibir datos mediante un servidor. Es decir **no existe un servidor** al cual se le envian las imagenes sino que todo el modelo está instalado en cada dispositivo
### 1.2.1 Ventajas de aprendizaje _en perimetro_
* Latencia: no hay ida y vuelta con un servidor.
* Privacidad: no es necesario que los datos salgan del dispositivo.
* Conectividad: no se requiere una conexión a Internet.
* Consumo de energía: las conexiones de red requieren mucha energía.

