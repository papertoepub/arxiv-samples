---
title: "Attention Is All You Need (Bilingüe EN+ES)"
authors:
  - "Ashish Vaswani"
  - "Noam Shazeer"
  - "Niki Parmar"
  - "Jakob Uszkoreit"
  - "et al."
source: "arXiv:1706.03762 · Bilingüe EN+ES · PaperToEPUB"
language: "es"
date_converted: 2026-12-28
tags:
  - academic-paper
  - study-pack
---

# Attention Is All You Need (Bilingüe EN+ES)

## 0. Guía de Estudio (Resumen y Glosario)

### Resumen Ejecutivo

El documento presenta la arquitectura Transformer, un modelo innovador para la transducción de secuencias basado exclusivamente en mecanismos de atención, eliminando por completo las redes recurrentes (RNN) y convolucionales. Esta arquitectura consta de una pila de codificadores y decodificadores simétricos que utilizan la autoatención escalada por producto escalar y redes feed-forward totalmente conectadas. Al prescindir de la computación secuencial inherente a las RNN, el Transformer permite una paralelización masiva durante el entrenamiento, reduciendo drásticamente el tiempo computacional necesario en múltiples GPUs.

### Puntos Clave del Artículo

- El modelo Transformer elimina por completo la recurrencia y las convoluciones, basándose exclusivamente en mecanismos de atención para modelar dependencias globales.
- La atención de producto escalar escalado incluye un factor de división por $\sqrt{d_k}$ para evitar que los gradientes de la función softmax se vuelvan extremadamente pequeños en dimensiones altas.
- La atención de múltiples cabezas (Multi-Head Attention) permite que el modelo atienda conjuntamente a información de diferentes subespacios de representación en distintas posiciones.
- El decodificador incorpora un enmascaramiento en la autoatención para impedir que las posiciones atiendan a posiciones futuras, preservando así la propiedad autorregresiva.
- Cada capa del codificador y decodificador incluye conexiones residuales seguidas de normalización de capas (Layer Normalization) alrededor de cada subcapa.
- El modelo alcanza un nuevo estado del arte en tareas de traducción automática (WMT 2014 inglés-alemán e inglés-francés) requiriendo una fracción del coste computacional de modelos anteriores.

### Glosario de Términos y Símbolos

| Término / Símbolo | Significado |
| :--- | :--- |
| Transformer | Arquitectura de red neuronal para transducción de secuencias basada exclusivamente en mecanismos de atención, sin recurrencia ni convoluciones. |
| Autoatención (Self-Attention) | Mecanismo de atención que relaciona diferentes posiciones de una única secuencia para calcular una representación interna de la misma. |
| Atención de Múltiples Cabezas (Multi-Head Attention) | Técnica que proyecta linealmente las consultas, claves y valores varias veces en paralelo, permitiendo al modelo atender a múltiples subespacios de información simultáneamente. |
| Atención de Producto Escalar Escalado (Scaled Dot-Product Attention) | Función de atención calculada multiplicando las consultas por las claves transpuestas, dividiendo por la raíz cuadrada de la dimensión de las claves $\sqrt{d_k}$ y aplicando softmax. |
| Propiedad Autorregresiva | Característica del decodificador donde la generación de un símbolo en la posición actual depende únicamente de los tokens generados en pasos anteriores. |
| Normalización de Capas (Layer Normalization) | Técnica de normalización aplicada después de cada subcapa junto con conexiones residuales para estabilizar y acelerar el entrenamiento. |
| Red Feed-Forward Posicional (Position-wise FFN) | Red totalmente conectada compuesta por dos transformaciones lineales con una activación ReLU intermedia, aplicada de forma idéntica e independiente a cada posición. |
| BLEU | Métrica de evaluación estándar utilizada para medir la calidad de la traducción automática comparando las secuencias generadas con traducciones de referencia. |

### Ecuaciones Clave Explicadas

#### Scaled Dot-Product Attention

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

> Calcula los pesos de atención multiplicando la matriz de consultas $Q$ por la transpuesta de las claves $K$, escalando por la raíz cuadrada de la dimensión de las claves $\sqrt{d_k}$, aplicando la función softmax y multiplicando por la matriz de valores $V$.

#### Multi-Head Attention

$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, ..., \text{head}_h)W^O$$

> Concatena las salidas de múltiples cabezas de atención ejecutadas en paralelo y proyecta el resultado final mediante una matriz de pesos aprendida $W^O$.

#### Position-wise Feed-Forward Networks

$$\text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2$$

> Aplica dos transformaciones lineales con una función de activación ReLU intermedia a cada posición de manera independiente.

---

## Tarjetas de Estudio (Preguntas y Respuestas / Repetición Espaciada)

**P1 (arquitectura):** ¿Cuál es la principal diferencia arquitectónica del Transformer en comparación con los modelos de traducción secuenciales tradicionales?
**R1:** El Transformer prescinde totalmente de la recurrencia (RNNs) y de las convoluciones, basándose exclusivamente en mecanismos de atención.

**P2 (mecanismo):** ¿Por qué se divide el producto escalar entre las consultas y las claves por $\sqrt{d_k}$ en la atención de producto escalar escalado?
**R2:** Para evitar que para valores grandes de $d_k$ los productos escalares crezcan demasiado en magnitud, lo que empujaría a la función softmax hacia regiones con gradientes extremadamente pequeños.

**P3 (mecanismo):** ¿Qué propósito cumple la máscara aplicada en la capa de autoatención del decodificador del Transformer?
**R3:** Impide que las posiciones atiendan a posiciones futuras (flujo de información hacia la izquierda), preservando así la propiedad autorregresiva durante la generación.

**P4 (formula):** ¿Cómo se define matemáticamente la función de atención de producto escalar escalado en el modelo Transformer?
**R4:** $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

**P5 (concepto):** ¿Qué ventaja aporta el mecanismo de atención de múltiples cabezas (Multi-Head Attention) frente a una única cabeza de atención?
**R5:** Permite al modelo atender conjuntamente a información procedente de diferentes subespacios de representación en distintas posiciones en lugar de promediarla.

**P6 (arquitectura):** ¿Qué operaciones componen la red feed-forward posicional (FFN) aplicada en cada capa del codificador y decodificador del Transformer?
**R6:** Consiste en dos transformaciones lineales separadas por una función de activación ReLU, aplicándose de forma idéntica e independiente a cada posición.

---

# Texto Completo

## Abstract / Resumen

The dominant sequence transduction models are based on complex recurrent or convolutional neural networks that include an encoder and a decoder. The best performing models also connect the encoder and decoder through an attention mechanism. We propose a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely. Experiments on two machine translation tasks show these models to be superior in quality while being more parallelizable and requiring significantly less time to train. Our model achieves 28.4 BLEU on the WMT 2014 English-to-German translation task, improving over the existing best results, including ensembles, by over 2 BLEU. On the WMT 2014 English-to-French translation task, our model establishes a new single-model state-of-the-art BLEU score of 41.8 after training for 3.5 days on eight GPUs, a small fraction of the training costs of the best models from the literature. We show that the Transformer generalizes well to other tasks by applying it successfully to English constituency parsing both with large and limited training data.

> Los modelos dominantes de transducción de secuencias se basan en redes neuronales recurrentes o convolucionales complejas que incluyen un codificador y un decodificador. Los modelos con mejor rendimiento también conectan el codificador y el decodificador mediante un mecanismo de atención. Proponemos una arquitectura de red nueva y sencilla, el Transformer, basada exclusivamente en mecanismos de atención, prescindiendo por completo de la recurrencia y las convoluciones. Los experimentos en dos tareas de traducción automática muestran que estos modelos son superiores en calidad a la vez que son más paralelizables y requieren mucho menos tiempo de entrenamiento. Nuestro modelo alcanza 28.4 BLEU en la tarea de traducción de inglés a alemán de WMT 2014, mejorando los resultados anteriores, incluidos los conjuntos de modelos (ensembles), en más de 2 BLEU. En la tarea de traducción de inglés a francés de WMT 2014, nuestro modelo establece una nueva puntuación BLEU de vanguardia para un solo modelo de 41.8 después de entrenar durante 3.5 días en ocho GPU, una pequeña fracción de los costes de entrenamiento de los mejores modelos de la literatura. Demostramos que el Transformer se generaliza bien a otras tareas al aplicarlo con éxito al análisis sintáctico de constituyentes en inglés tanto con datos de entrenamiento grandes como limitados.

## 1. Introduction / 1. Introducción

Recurrent neural networks, long short-term memory [13] and gated recurrent [7] neural networks in particular, have been firmly established as state of the art approaches in sequence modeling and transduction problems such as language modeling and machine translation [35, 2, 5]. Numerous efforts have since continued to push the boundaries of recurrent language models and encoder-decoder architectures [38, 24, 15].

> Las redes neuronales recurrentes, en particular la memoria a corto plazo y largo plazo [13] y las redes neuronales recurrentes con puertas [7], se han establecido firmemente como los enfoques de vanguardia en problemas de modelado y transducción de secuencias, tales como el modelado de lenguaje y la traducción automática [35, 2, 5]. Desde entonces, numerosos esfuerzos han continuado ampliando los límites de los modelos de lenguaje recurrentes y las arquitecturas de codificador-decodificador [38, 24, 15].

Recurrent models typically factor computation along the symbol positions of the input and output sequences. Aligning the positions to steps in computation time, they generate a sequence of hidden states $h_t$, as a function of the previous hidden state $h_{t-1}$ and the input for position $t$. This inherently sequential nature precludes parallelization within training examples, which becomes critical at longer sequence lengths, as memory constraints limit batching across examples. Recent work has achieved significant improvements in computational efficiency through factorization tricks [21] and conditional computation [32], while also improving model performance in case of the latter. The fundamental constraint of sequential computation, however, remains.

> Los modelos recurrentes suelen factorizar el cálculo a lo largo de las posiciones de los símbolos de las secuencias de entrada y salida. Al alinear las posiciones con los pasos en el tiempo de cálculo, generan una secuencia de estados ocultos $h_t$, como una función del estado oculto anterior $h_{t-1}$ y la entrada para la posición $t$. Esta naturaleza intrínsecamente secuencial impide la paralelización dentro de los ejemplos de entrenamiento, lo cual se vuelve crítico en longitudes de secuencia más largas, ya que las restricciones de memoria limitan el procesamiento por lotes entre ejemplos. Trabajos recientes han logrado mejoras significativas en la eficiencia computacional mediante trucos de factorización [21] and y cálculo condicional [32], mejorando también el rendimiento del modelo en el caso de este último. Sin embargo, la restricción fundamental del cálculo secuencial permanece.

Attention mechanisms have become an integral part of compelling sequence modeling and transduction models in various tasks, allowing modeling of dependencies without regard to their distance in the input or output sequences [2, 19]. In all but a few cases [27], however, such attention mechanisms are used in conjunction with a recurrent network.

> Los mecanismos de atención se han convertido en una parte integral de los modelos convincentes de modelado y transducción de secuencias en diversas tareas, permitiendo modelar dependencias sin importar su distancia en las secuencias de entrada o salida [2, 19]. Sin embargo, en casi todos los casos [27], dichos mecanismos de atención se utilizan junto con una red recurrente.

In this work we propose the Transformer, a model architecture eschewing recurrence and instead relying entirely on an attention mechanism to draw global dependencies between input and output. The Transformer allows for significantly more parallelization and can reach a new state of the art in translation quality after being trained for as little as twelve hours on eight P100 GPUs.

> En este trabajo proponemos el Transformer, una arquitectura de modelo que prescinde de la recurrencia y se basa en cambio enteramente en un mecanismo de atención para establecer dependencias globales entre la entrada y la salida. El Transformer permite una paralelización significativamente mayor y puede alcanzar un nuevo estado del arte en calidad de traducción después de ser entrenado durante tan solo doce horas en ocho GPU P100.

## 2. Background / 2. Antecedentes

The goal of reducing sequential computation also forms the foundation of the Extended Neural GPU [16], ByteNet [18] and ConvS2S [9], all of which use convolutional neural networks as basic building block, computing hidden representations in parallel for all input and output positions. In these models, the number of operations required to relate signals from two arbitrary input or output positions grows in the distance between positions, linearly for ConvS2S and logarithmically for ByteNet. This makes it more difficult to learn dependencies between distant positions [12]. In the Transformer this is reduced to a constant number of operations, albeit at the cost of reduced effective resolution due to averaging attention-weighted positions, an effect we counteract with Multi-Head Attention as described in section 3.2.

> El objetivo de reducir el cálculo secuencial también constituye la base de Extended Neural GPU [16], ByteNet [18] y ConvS2S [9], los cuales utilizan redes neuronales convolucionales como bloque de construcción básico, calculando representaciones ocultas en paralelo para todas las posiciones de entrada y salida. En estos modelos, el número de operaciones requeridas para relacionar señales de dos posiciones de entrada o salida arbitrarias crece con la distancia entre las posiciones, de forma lineal para ConvS2S y logarítmica para ByteNet. Esto dificulta el aprendizaje de dependencias entre posiciones distantes [12]. En el Transformer, esto se reduce a un número constante de operaciones, aunque a costa de una resolución efectiva reducida debido al promedio de las posiciones ponderadas por la atención, un efecto que contrarrestamos con la Atención de Cabezas Múltiples (Multi-Head Attention) como se describe en la sección 3.2.

Self-attention, sometimes called intra-attention is an attention mechanism relating different positions of a single sequence in order to compute a representation of the sequence. Self-attention has been used successfully in a variety of tasks including reading comprehension, abstractive summarization, textual entailment and learning task-independent sentence representations [4, 27, 28, 22].

> La autoatención (self-attention), a veces llamada atención intra-secuencia (intra-attention), es un mecanismo de atención que relaciona diferentes posiciones de una sola secuencia para calcular una representación de la misma. La autoatención se ha utilizado con éxito en una variedad de tareas que incluyen la comprensión lectora, el resumen abstractivo, la implicación textual y el aprendizaje de representaciones de oraciones independientes de la tarea [4, 27, 28, 22].

End-to-end memory networks are based on a recurrent attention mechanism instead of sequence-aligned recurrence and have been shown to perform well on simple-language question answering and language modeling tasks [34].

> Las redes de memoria de extremo a extremo (end-to-end memory networks) se basan en un mecanismo de atención recurrente en lugar de una recurrencia alineada con la secuencia, y se ha demostrado que funcionan bien en tareas de respuesta a preguntas en lenguaje sencillo y de modelado de lenguaje [34].

To the best of our knowledge, however, the Transformer is the first transduction model relying entirely on self-attention to compute representations of its input and output without using sequence-aligned RNNs or convolution. In the following sections, we will describe the Transformer, motivate self-attention and discuss its advantages over models such as [17, 18] and [9].

> Sin embargo, hasta donde sabemos, el Transformer es el primer modelo de transducción que se basa enteramente en la autoatención para calcular representaciones de su entrada y salida sin utilizar RNNs alineadas con secuencias o convoluciones. En las siguientes secciones, describiremos el Transformer, motivaremos la autoatención y discutiremos sus ventajas sobre modelos como [17, 18] y [9].

## 3. Model Architecture / 3. Arquitectura del modelo

Most competitive neural sequence transduction models have an encoder-decoder structure [5, 2, 35]. Here, the encoder maps an input sequence of symbol representations $(x_1, ..., x_n)$ to a sequence of continuous representations $\mathbf{z} = (z_1, ..., z_n)$. Given $\mathbf{z}$, the decoder then generates an output sequence $(y_1, ..., y_m)$ of symbols one element at a time. At each step the model is auto-regressive [10], consuming the previously generated symbols as additional input when generating the next.

> La mayoría de los modelos competitivos de transducción de secuencias neuronales tienen una estructura de codificador-decodificador [5, 2, 35]. Aquí, el codificador asigna una secuencia de entrada de representaciones de símbolos $(x_1, ..., x_n)$ a una secuencia de representaciones continuas $\mathbf{z} = (z_1, ..., z_n)$. Dado $\mathbf{z}$, el decodificador genera entonces una secuencia de salida $(y_1, ..., y_m)$ de símbolos, un elemento a la vez. En cada paso, el modelo es autorregresivo [10], consumiendo los símbolos generados previamente como entrada adicional al generar el siguiente.

> **[Figura (fig1 — pág. 3)]:** Figure 1: The Transformer - model architecture. — [Figura 1: El Transformer: arquitectura del modelo.]

The Transformer follows this overall architecture using stacked self-attention and point-wise, fully connected layers for both the encoder and decoder, shown in the left and right halves of Figure 1, respectively.

> El Transformer sigue esta arquitectura general utilizando autoatención apilada y capas totalmente conectadas puntuales tanto para el codificador como para el decodificador, mostradas en las mitades izquierda y derecha de la Figura 1, respectivamente.

### 3.1 Encoder and Decoder Stacks / 3.1 Pilas de codificador y decodificador

**Encoder:** The encoder is composed of a stack of $N = 6$ identical layers. Each layer has two sub-layers. The first is a multi-head self-attention mechanism, and the second is a simple, position-wise fully connected feed-forward network. We employ a residual connection [11] around each of the two sub-layers, followed by layer normalization [1]. That is, the output of each sub-layer is $\text{LayerNorm}(x + \text{Sublayer}(x))$, where $\text{Sublayer}(x)$ is the function implemented by the sub-layer itself. To facilitate these residual connections, all sub-layers in the model, as well as the embedding layers, produce outputs of dimension $d_{\text{model}} = 512$.

> **Codificador:** El codificador está compuesto por una pila de $N = 6$ capas idénticas. Cada capa tiene dos subcapas. La primera es un mecanismo de autoatención de cabezas múltiples y la segunda es una red feed-forward sencilla, totalmente conectada y aplicada por posición. Empleamos una conexión residual [11] alrededor de cada una de las dos subcapas, seguida de una normalización de capa [1]. Es decir, la salida de cada subcapa es $\text{LayerNorm}(x + \text{Sublayer}(x))$, donde $\text{Sublayer}(x)$ es la función implementada por la propia subcapa. Para facilitar estas conexiones residuales, todas las subcapas del modelo, así como las capas de incrustación (embedding), producen salidas de dimensión $d_{\text{model}} = 512$.

**Decoder:** The decoder is also composed of a stack of $N = 6$ identical layers. In addition to the two sub-layers in each encoder layer, the decoder inserts a third sub-layer, which performs multi-head attention over the output of the encoder stack. Similar to the encoder, we employ residual connections around each of the sub-layers, followed by layer normalization. We also modify the self-attention sub-layer in the decoder stack to prevent positions from attending to subsequent positions. This masking, combined with fact that the output embeddings are offset by one position, ensures that the predictions for position $i$ can depend only on the known outputs at positions less than $i$.

> **Decodificador:** El decodificador también está compuesto por una pila de $N = 6$ capas idénticas. Además de las dos subcapas de cada capa del codificador, el decodificador inserta una tercera subcapa, que realiza la atención de cabezas múltiples sobre la salida de la pila del codificador. De manera similar al codificador, empleamos conexiones residuales alrededor de cada una de las subcapas, seguidas de una normalización de capa. También modificamos la subcapa de autoatención en la pila del decodificador para evitar que las posiciones atiendan a posiciones posteriores. Este enmascaramiento, combinado con el hecho de que las incrustaciones de salida están desplazadas una posición, garantiza que las predicciones para la posición $i$ solo puedan depender de las salidas conocidas en posiciones menores que $i$.

### 3.2 Attention / 3.2 Atención

An attention function can be described as mapping a query and a set of key-value pairs to an output, where the query, keys, values, and output are all vectors. The output is computed as a weighted sum of the values, where the weight assigned to each value is computed by a compatibility function of the query with the corresponding key.

> Una función de atención se puede describir como el mapeo de una consulta y un conjunto de pares de clave-valor a una salida, donde la consulta, las claves, los valores y la salida son vectores. La salida se calcula como una suma ponderada de los valores, donde el peso asignado a cada valor se calcula mediante una función de compatibilidad de la consulta con la clave correspondiente.

> **[Figura (fig2 — pág. 4)]:** Figure 2: (left) Scaled Dot-Product Attention. (right) Multi-Head Attention consists of several attention layers running in parallel. — [Figura 2: (izquierda) Atención de producto escalar con escala. (derecha) La atención de cabezas múltiples consta de varias capas de atención que se ejecutan en paralelo.]

#### 3.2.1 Scaled Dot-Product Attention / 3.2.1 Atención de producto escalar con escala

We call our particular attention "Scaled Dot-Product Attention" (Figure 2). The input consists of queries and keys of dimension $d_k$, and values of dimension $d_v$. We compute the dot products of the query with all keys, divide each by $\sqrt{d_k}$, and apply a softmax function to obtain the weights on the values.

> A nuestra atención en particular la denominamos "Atención de producto escalar con escala" (Figura 2). La entrada consta de consultas y claves de dimensión $d_k$, y valores de dimensión $d_v$. Calculamos los productos escalares de la consulta con todas las claves, dividimos cada uno por $\sqrt{d_k}$ y aplicamos una función softmax para obtener los pesos sobre los valores.

In practice, we compute the attention function on a set of queries simultaneously, packed together into a matrix $Q$. The keys and values are also packed together into matrices $K$ and $V$. We compute the matrix of outputs as:

> En la práctica, calculamos la función de atención en un conjunto de consultas simultáneamente, empaquetadas juntas en una matriz $Q$. Las claves y los valores también se empaquetan en matrices $K$ y $V$. Calculamos la matriz de salidas como:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V \tag{1}$$

The two most commonly used attention functions are additive attention [2], and dot-product (multiplicative) attention. Dot-product attention is identical to our algorithm, except for the scaling factor of $\frac{1}{\sqrt{d_k}}$. Additive attention computes the compatibility function using a feed-forward network with a single hidden layer. While the two are similar in theoretical complexity, dot-product attention is much faster and more space-efficient in practice, since it can be implemented using highly optimized matrix multiplication code.

> Las dos funciones de atención más utilizadas son la atención aditiva [2] y la atención de producto escalar (multiplicativa). La atención de producto escalar es idéntica a nuestro algoritmo, excepto por el factor de escala de $\frac{1}{\sqrt{d_k}}$. La atención aditiva calcula la función de compatibilidad utilizando una red feed-forward con una sola capa oculta. Si bien ambas son similares en complejidad teórica, la atención de producto escalar es mucho más rápida y eficiente en espacio en la práctica, ya que se puede implementar utilizando código de multiplicación de matrices altamente optimizado.

While for small values of $d_k$ the two mechanisms perform similarly, additive attention outperforms dot product attention without scaling for larger values of $d_k$ [3]. We suspect that for large values of $d_k$, the dot products grow large in magnitude, pushing the softmax function into regions where it has extremely small gradients^[4]. To counteract this effect, we scale the dot products by $\frac{1}{\sqrt{d_k}}$.

> Si bien para valores pequeños de $d_k$ ambos mecanismos tienen un rendimiento similar, la atención aditiva supera a la atención de producto escalar sin escala para valores más grandes de $d_k$ [3]. Sospechamos que para valores grandes de $d_k$, los productos escalares crecen en magnitud, empujando la función softmax hacia regiones donde tiene gradientes extremadamente pequeños^[4]. Para contrarrestar este efecto, escalamos los productos escalares por $\frac{1}{\sqrt{d_k}}$.

#### 3.2.2 Multi-Head Attention / 3.2.2 Atención de cabezas múltiples

Instead of performing a single attention function with $d_{\text{model}}$-dimensional keys, values and queries, we found it beneficial to linearly project the queries, keys and values $h$ times with different, learned linear projections to $d_k$, $d_k$ and $d_v$ dimensions, respectively. On each of these projected versions of queries, keys and values we then perform the attention function in parallel, yielding $d_v$-dimensional output values. These are concatenated and once again projected, resulting in the final values, as depicted in Figure 2.

> En lugar de realizar una sola función de atención con claves, valores y consultas de dimensión $d_{\text{model}}$, nos pareció beneficioso proyectar linealmente las consultas, las claves y los valores $h$ veces con diferentes proyecciones lineales aprendidas a dimensiones $d_k$, $d_k$ y $d_v$, respectivamente. En cada una de estas versiones proyectadas de consultas, claves y valores, realizamos la función de atención en paralelo, obteniendo valores de salida de dimensión $d_v$. Estos se concatenan y se vuelven a proyectar, dando como resultado los valores finales, tal como se muestra en la Figura 2.

Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions. With a single attention head, averaging inhibits this.

> La atención de cabezas múltiples permite que el modelo atienda conjuntamente a información de diferentes subespacios de representación en distintas posiciones. Con una sola cabeza de atención, el promedio inhibe esto.

$$\begin{aligned}
\text{MultiHead}(Q, K, V) &= \text{Concat}(\text{head}_1, ..., \text{head}_h)W^O \\
\text{where } \text{head}_i &= \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)
\end{aligned}$$

Where the projections are parameter matrices $W_i^Q \in \mathbb{R}^{d_{\text{model}} \times d_k}$, $W_i^K \in \mathbb{R}^{d_{\text{model}} \times d_k}$, $W_i^V \in \mathbb{R}^{d_{\text{model}} \times d_v}$ and $W^O \in \mathbb{R}^{hd_v \times d_{\text{model}}}$.

> Donde las proyecciones son matrices de parámetros $W_i^Q \in \mathbb{R}^{d_{\text{model}} \times d_k}$, $W_i^K \in \mathbb{R}^{d_{\text{model}} \times d_k}$, $W_i^V \in \mathbb{R}^{d_{\text{model}} \times d_v}$ y $W^O \in \mathbb{R}^{hd_v \times d_{\text{model}}}$.

In this work we employ $h = 8$ parallel attention layers, or heads. For each of these we use $d_k = d_v = d_{\text{model}}/h = 64$. Due to the reduced dimension of each head, the total computational cost is similar to that of single-head attention with full dimensionality.

> En este trabajo empleamos $h = 8$ capas de atención paralelas, o cabezas. Para cada una de estas utilizamos $d_k = d_v = d_{\text{model}}/h = 64$. Debido a la dimensión reducida de cada cabeza, el costo computacional total es similar al de la atención de una sola cabeza con dimensionalidad completa.

#### 3.2.3 Applications of Attention in our Model / 3.2.3 Aplicaciones de la atención en nuestro modelo

The Transformer uses multi-head attention in three different ways:

> El Transformer utiliza la atención de cabezas múltiples de tres formas diferentes:

- In "encoder-decoder attention" layers, the queries come from the previous decoder layer, and the memory keys and values come from the output of the encoder. This allows every position in the decoder to attend over all positions in the input sequence. This mimics the typical encoder-decoder attention mechanisms in sequence-to-sequence models such as [38, 2, 9].
- The encoder contains self-attention layers. In a self-attention layer all of the keys, values and queries come from the same place, in this case, the output of the previous layer in the encoder. Each position in the encoder can attend to all positions in the previous layer of the encoder.
- Similarly, self-attention layers in the decoder allow each position in the decoder to attend to all positions in the decoder up to and including that position. We need to prevent leftward information flow in the decoder to preserve the auto-regressive property. We implement this inside of scaled dot-product attention by masking out (setting to $-\infty$) all values in the input of the softmax which correspond to illegal connections. See Figure 2.

> - En las capas de "atención codificador-decodificador", las consultas provienen de la capa anterior del decodificador, y las claves y los valores de la memoria provienen de la salida del codificador. Esto permite que cada posición en el decodificador atienda a todas las posiciones en la secuencia de entrada. Esto imita los mecanismos típicos de atención codificador-decodificador en modelos de secuencia a secuencia como [38, 2, 9].
> - El codificador contiene capas de autoatención. En una capa de autoatención, todas las claves, valores y consultas provienen del mismo lugar, en este caso, la salida de la capa anterior en el codificador. Cada posición en el codificador puede atender a todas las posiciones en la capa anterior del codificador.
> - De manera similar, las capas de autoatención en el decodificador permiten que cada posición en el decodificador atienda a todas las posiciones en el decodificador hasta esa posición inclusive. Necesitamos evitar el flujo de información hacia la izquierda en el decodificador para preservar la propiedad autorregresiva. Implementamos esto dentro de la atención de producto escalar con escala enmascarando (estableciendo en $-\infty$) todos los valores en la entrada del softmax que corresponden a conexiones ilegales. Véase la Figura 2.

### 3.3 Position-wise Feed-Forward Networks / 3.3 Redes feed-forward por posición

In addition to attention sub-layers, each of the layers in our encoder and decoder contains a fully connected feed-forward network, which is applied to each position separately and identically. This consists of two linear transformations with a ReLU activation in between.

> Además de las subcapas de atención, cada una de las capas de nuestro codificador y decodificador contiene una red feed-forward totalmente conectada, la cual se aplica a cada posición de forma separada e idéntica. Esta consiste en dos transformaciones lineales con una activación ReLU en medio.

$$\text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2 \tag{2}$$

While the linear transformations are the same across different positions, they use different parameters from layer to layer. Another way of describing this is as two convolutions with kernel size $1$. The dimensionality of input and output is $d_{\text{model}} = 512$, and the inner-layer has dimensionality $d_{ff} = 2048$.

> Si bien las transformaciones lineales son las mismas en las distintas posiciones, emplean parámetros diferentes de una capa a otra. Otra forma de describir esto es como dos convoluciones con un tamaño de núcleo de 1. La dimensionalidad de la entrada y la salida es $d_{\text{model}} = 512$, y la capa interna tiene una dimensionalidad de $d_{ff} = 2048$.

### 3.4 Embeddings and Softmax / 3.4 Incrustaciones y Softmax

Similarly to other sequence transduction models, we use learned embeddings to convert the input tokens and output tokens to vectors of dimension $d_{\text{model}}$. We also use the usual learned linear transformation and softmax function to convert the decoder output to predicted next-token probabilities. In our model, we share the same weight matrix between the two embedding layers and the pre-softmax linear transformation, similar to [30]. In the embedding layers, we multiply those weights by $\sqrt{d_{\text{model}}}$.

> De manera similar a otros modelos de transducción de secuencias, utilizamos incrustaciones aprendidas para convertir los tokens de entrada y de salida en vectores de dimensión $d_{\text{model}}$. También empleamos la habitual transformación lineal aprendida y la función softmax para convertir la salida del decodificador en probabilidades predichas del siguiente token. En nuestro modelo, compartimos la misma matriz de pesos entre las dos capas de incrustación y la transformación lineal previa a la función softmax, de manera similar a [30]. En las capas de incrustación, multiplicamos dichos pesos por $\sqrt{d_{\text{model}}}$.

---

*[4] To illustrate why the dot products get large, assume that the components of $q$ and $k$ are independent random variables with mean $0$ and variance $1$. Then their dot product, $q \cdot k = \sum_{i=1}^{d_k} q_i k_i$, has mean $0$ and variance $d_k$.*

> *[4] Para ilustrar por qué los productos escalares se vuelven grandes, supongamos que los componentes de $q$ y $k$ son variables aleatorias independientes con media 0 y varianza 1. Entonces, su producto escalar, $q \cdot k = \sum_{i=1}^{d_k} q_i k_i$, tiene media 0 y varianza $d_k$.*
