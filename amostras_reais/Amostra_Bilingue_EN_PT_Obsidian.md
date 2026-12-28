---
title: "Batch Normalization: Accelerating Deep Network Training (Bilíngue EN+PT)"
authors:
  - "Sergey Ioffe"
  - "Christian Szegedy"
source: "arXiv:1502.03167 · Bilíngue EN+PT · PaperToEPUB"
language: "pt"
date_converted: 2026-12-28
tags:
  - academic-paper
  - study-pack
---

# Batch Normalization: Accelerating Deep Network Training (Bilíngue EN+PT)

## 0. Guia de Estudo (Resumo & Glossário)

### Resumo Executivo

O treinamento de redes neurais profundas é dificultado pela mudança contínua na distribuição das entradas de cada camada à medida que os parâmetros das camadas anteriores se alteram, um fenômeno denominado mudança interna de covariável ("internal covariate shift"). Esse efeito desacelera o aprendizado, obriga o uso de taxas de aprendizado menores, dificulta a inicialização de pesos e empurra as ativações para regimes de saturação em funções não lineares como a sigmoide.

Para solucionar esse problema, a Normalização em Lotes ("Batch Normalization" ou BN) insere uma transformação arquitetural que normaliza as ativações de cada minilote para possuírem média zero e variância unitária. Adicionalmente, são introduzidos parâmetros de escala ($\gamma$) e deslocamento ($\beta$) aprendíveis para preservar a capacidade expressiva da rede. Esse mecanismo estabiliza o fluxo de gradientes, mitiga o problema do gradiente que desaparece e permite o uso de taxas de aprendizado consideravelmente mais altas.

Como consequência científica e prática, a Normalização em Lotes acelera dramaticamente o treinamento de redes profundas, reduz a dependência de inicializações cuidadosas e atua como um regularizador eficaz — dispensando ou reduzindo o uso de Dropout. Na prática, redes normalizadas por lotes atingem a mesma acurácia com uma fração dos passos de treinamento e superam o estado da arte em tarefas complexas de visão computacional.

### Principais Pontos do Artigo

- A mudança interna de covariável ("internal covariate shift") desacelera o treinamento ao exigir taxas de aprendizado baixas e dificultar o uso de não linearidades saturantes.
- A Normalização em Lotes (BN) normaliza cada recurso independentemente para ter média zero e variância um dentro de cada minilote de dados.
- Parâmetros de escala ($\gamma$) e deslocamento ($\beta$) são aprendidos conjuntamente para restaurar a capacidade representativa original da camada, permitindo inclusive representar a transformação identidade.
- A BN atua como regularizador, reduzindo a necessidade de técnicas tradicionais de prevenção de overfitting, como o Dropout.
- Durante a inferência, as estatísticas de média e variância baseadas nos minilotes são substituídas por estimativas populacionais fixas para garantir predeterminação e determinismo nas predições.
- Em redes convolucionais, a normalização é aplicada conjuntamente em todos os locais espaciais de um mesmo mapa de características, preservando a propriedade convolucional.

### Glossário de Termos e Símbolos

| Termo / Símbolo | Significado |
| :--- | :--- |
| Mudança interna de covariável | Alteração na distribuição das ativações internas de uma rede neural profunda causada pela atualização contínua dos parâmetros das camadas precedentes durante o treinamento. |
| Transformação BN | Operação matemática que normaliza os valores de ativação de um minilote subtraindo sua média e dividindo pelo desvio padrão, seguida por um reescalonamento e deslocamento com parâmetros $\gamma$ e $\beta$. |
| Minilote | Subconjunto de exemplos de treinamento utilizado em cada passo do algoritmo de gradiente estocástico (SGD) para estimar o gradiente da função de perda e calcular estatísticas locais. |
| Parâmetros de escala e deslocamento ($\gamma, \beta$) | Parâmetros afins aprendíveis introduzidos na camada de normalização para garantir que a rede possa reverter a normalização caso isso seja ideal para o aprendizado. |
| Gradiente que desaparece | Fenômeno em redes profundas onde os gradientes retropropagados tornam-se extremamente próximos de zero devido à saturação de funções de ativação, estagnando o aprendizado. |
| Regularização | Estratégia aplicada para reduzir o erro de generalização de um modelo de aprendizado de máquina, prevenindo o sobreajuste ("overfitting") aos dados de treinamento. |
| Derivada Jacobiana | Matriz de todas as derivadas parciais de primeira ordem de uma função vetorial, essencial para o cálculo correto da retropropagação através de operações de normalização. |
| Transformação identidade | Função matemática que retorna exatamente o mesmo argumento de entrada sem modificá-lo, cuja representação é garantida na BN através dos parâmetros afins. |

### Equações-Chave Explicadas

#### Transformação de Normalização em Lotes (BN)

$$y_i = \gamma \frac{x_i - \mu_B}{\sqrt{\sigma^2_B + \epsilon}} + \beta$$

> Normaliza a ativação $x_i$ subtraindo a média do minilote $\mu_B$ e dividindo pela raiz quadrada da variância do minilote $\sigma^2_B$ (com constante de estabilidade numérica $\epsilon$), aplicando em seguida um ganho de escala $\gamma$ e um deslocamento $\beta$.

#### Média do Minilote

$$\mu_B = \frac{1}{m} \sum_{i=1}^{m} x_i$$

> Calcula a média aritmética da ativação $x$ considerando os $m$ exemplos presentes no minilote corrente $B$.

#### Variância do Minilote

$$\sigma^2_B = \frac{1}{m} \sum_{i=1}^{m} (x_i - \mu_B)^2$$

> Calcula a variância amostral da ativação $x$ em relação à média do minilote $\mu_B$ para um lote de tamanho $m$.

---

## Flashcards (Perguntas e Respostas / Repetição Espaçada)

**P1 (conceito):** O que é a mudança interna de covariável ("internal covariate shift") no contexto de redes neurais profundas?
**R1:** É a alteração constante na distribuição das entradas de cada camada oculta da rede, causada pelas atualizações contínuas dos parâmetros das camadas anteriores durante o treinamento.

**P2 (mecanismo):** Qual é a principal função dos parâmetros $\gamma$ e $\beta$ introduzidos na Normalização em Lotes?
**R2:** Eles escalam e deslocam os valores normalizados por meio de uma transformação afim aprendível, restaurando a capacidade representativa da rede e permitindo inclusive representar a função identidade.

**P3 (otimizacao):** Por que o uso da Normalização em Lotes permite o emprego de taxas de aprendizado muito mais altas?
**R3:** Porque a BN impede que pequenas alterações nos parâmetros das camadas profundas se ampliem em mudanças desastrosas nas ativações, estabilizando a propagação de gradientes e evitando saturações.

**P4 (regularizacao):** Como a Normalização em Lotes afeta a necessidade de utilizar Dropout em redes neurais profundas?
**R4:** A BN atua como um regularizador estocástico devido ao uso de estatísticas de minilotes, o que frequentemente permite eliminar ou reduzir drasticamente a força do Dropout.

**P5 (inferencia):** Quais estatísticas são utilizadas para realizar a normalização durante a fase de inferência (teste) em redes treinadas com Normalização em Lotes?
**R5:** Utilizam-se as estatísticas populacionais globais (média e variância estimadas cumulativamente ou por médias móveis durante o treinamento) em vez de estatísticas calculadas por minilotes isolados.

**P6 (convolucao):** Como a Normalização em Lotes é adaptada para camadas convolucionais?
**R6:** A normalização é aplicada conjuntamente em todos os locais espaciais de um mesmo mapa de características dentro do minilote, compartilhando um único par de parâmetros $\gamma$ e $\beta$ por mapa.

---

# Texto Completo

## Abstract / Resumo

Training Deep Neural Networks is complicated by the fact that the distribution of each layer’s inputs changes during training, as the parameters of the previous layers change. This slows down the training by requiring lower learning rates and careful parameter initialization, and makes it notoriously hard to train models with saturating nonlinearities. We refer to this phenomenon as internal covariate shift, and address the problem by normalizing layer inputs. Our method draws its strength from making normalization a part of the model architecture and performing the normalization for each training mini-batch. Batch Normalization allows us to use much higher learning rates and be less careful about initialization. It also acts as a regularizer, in some cases eliminating the need for Dropout. Applied to a state-of-the-art image classification model, Batch Normalization achieves the same accuracy with 14 times fewer training steps, and beats the original model by a significant margin. Using an ensemble of batch-normalized networks, we improve upon the best published result on ImageNet classification: reaching 4.9% top-5 validation error (and 4.8% test error), exceeding the accuracy of human raters.

> O treinamento de redes neurais profundas é complicado pelo fato de que a distribuição das entradas de cada camada muda durante o treinamento, à medida que os parâmetros das camadas anteriores são alterados. Isso retarda o treinamento ao exigir taxas de aprendizado mais baixas e uma inicialização cuidadosa dos parâmetros, além de tornar notoriamente difícil o treinamento de modelos com não linearidades saturantes. Referimo-nos a esse fenômeno como mudança interna de covariável e abordamos o problema normalizando as entradas das camadas. Nosso método extrai sua força ao tornar a normalização parte da arquitetura do modelo e ao realizar a normalização para cada minilote de treinamento. A Normalização em Lote (Batch Normalization) nos permite usar taxas de aprendizado muito mais altas e ser menos cautelosos quanto à inicialização. Ela também atua como um regularizador, em alguns casos eliminando a necessidade de Dropout. Aplicada a um modelo de classificação de imagens de última geração, a Normalização em Lote alcança a mesma precisão com 14 vezes menos etapas de treinamento e supera o modelo original por uma margem significativa. Usando um conjunto de redes normalizadas em lote, melhoramos o melhor resultado publicado na classificação ImageNet: atingindo 4,9% de erro de validação top-5 (e 4,8% de erro de teste), superando a precisão de avaliadores humanos.

## 1 Introduction / 1 Introdução

Deep learning has dramatically advanced the state of the art in vision, speech, and many other areas. Stochastic gradient descent (SGD) has proved to be an effective way of training deep networks, and SGD variants such as momentum (Sutskever et al., 2013) and Adagrad (Duchi et al., 2011) have been used to achieve state of the art performance. SGD optimizes the parameters $\Theta$ of the network, so as to minimize the loss

> O aprendizado profundo avançou drasticamente o estado da arte em visão, fala e muitas outras áreas. O gradiente descendente estocástico (SGD) provou ser uma maneira eficaz de treinar redes profundas, e variantes do SGD, como momentum (Sutskever et al., 2013) e Adagrad (Duchi et al., 2011), têm sido usadas para alcançar um desempenho de última geração. O SGD otimiza os parâmetros $\Theta$ da rede, de modo a minimizar a perda

$$\Theta = \arg \min_{\Theta} \frac{1}{N} \sum_{i=1}^{N} \ell(x_i, \Theta)$$

where $x_{1...N}$ is the training data set. With SGD, the training proceeds in steps, and at each step we consider a mini-batch $x_{1...m}$ of size $m$. The mini-batch is used to approximate the gradient of the loss function with respect to the parameters, by computing $\frac{1}{m} \frac{\partial\ell(x_i, \Theta)}{\partial\Theta}$.

> onde $x_{1...N}$ é o conjunto de dados de treinamento. Com o SGD, o treinamento prossegue em etapas e, a cada etapa, consideramos um minilote $x_{1...m}$ de tamanho $m$. O minilote é usado para aproximar o gradiente da função de perda em relação aos parâmetros, calculando $\frac{1}{m} \frac{\partial\ell(x_i, \Theta)}{\partial\Theta}$.

Using mini-batches of examples, as opposed to one example at a time, is helpful in several ways. First, the gradient of the loss over a mini-batch is an estimate of the gradient over the training set, whose quality improves as the batch size increases. Second, computation over a batch can be much more efficient than $m$ computations for individual examples, due to the parallelism afforded by the modern computing platforms.

> O uso de minilotes de exemplos, em oposição a um exemplo de cada vez, é útil de várias maneiras. Primeiro, o gradiente da perda sobre um minilote é uma estimativa do gradiente sobre o conjunto de treinamento, cuja qualidade melhora à medida que o tamanho do lote aumenta. Segundo, o cálculo sobre um lote pode ser muito mais eficiente do que os cálculos $m$ para exemplos individuais, devido ao paralelismo proporcionado pelas plataformas de computação modernas.

While stochastic gradient is simple and effective, it requires careful tuning of the model hyper-parameters, specifically the learning rate used in optimization, as well as the initial values for the model parameters. The training is complicated by the fact that the inputs to each layer are affected by the parameters of all preceding layers – so that small changes to the network parameters amplify as the network becomes deeper.

> Embora o gradiente estocástico seja simples e eficaz, ele requer um ajuste cuidadoso dos hiperparâmetros do modelo, especificamente a taxa de aprendizado usada na otimização, bem como os valores iniciais para os parâmetros do modelo. O treinamento é complicado pelo fato de que as entradas de cada camada são afetadas pelos parâmetros de todas as camadas anteriores – de modo que pequenas alterações nos parâmetros da rede se amplificam à medida que a rede se torna mais profunda.

The change in the distributions of layers’ inputs presents a problem because the layers need to continuously adapt to the new distribution. When the input distribution to a learning system changes, it is said to experience covariate shift (Shimodaira, 2000). This is typically handled via domain adaptation (Jiang, 2008). However, the notion of covariate shift can be extended beyond the learning system as a whole, to apply to its parts, such as a sub-network or a layer. Consider a network computing $\ell = F_2(F_1(u, \Theta_1), \Theta_2)$ where $F_1$ and $F_2$ are arbitrary transformations, and the parameters $\Theta_1, \Theta_2$ are to be learned so as to minimize the loss $\ell$. Learning $\Theta_2$ can be viewed as if the inputs $x = F_1(u, \Theta_1)$ are fed into the sub-network $\ell = F_2(x, \Theta_2)$.

> A mudança nas distribuições das entradas das camadas apresenta um problema porque as camadas precisam se adaptar continuamente à nova distribuição. Quando a distribuição de entrada de um sistema de aprendizado muda, diz-se que ele sofre uma mudança de covariável (Shimodaira, 2000). Isso é normalmente tratado por meio de adaptação de domínio (Jiang, 2008). No entanto, a noção de mudança de covariável pode ser estendida para além do sistema de aprendizado como um todo, para se aplicar às suas partes, como uma sub-rede ou uma camada. Considere uma rede calculando $\ell = F_2(F_1(u, \Theta_1), \Theta_2)$ onde $F_1$ e $F_2$ são transformações arbitrárias, e os parâmetros $\Theta_1, \Theta_2$ devem ser aprendidos de modo a minimizar a perda $\ell$. Aprender $\Theta_2$ pode ser visto como se as entradas $x = F_1(u, \Theta_1)$ fossem alimentadas na sub-rede $\ell = F_2(x, \Theta_2)$.

For example, a gradient descent step 

> Por exemplo, uma etapa de gradiente descendente

$$\Theta_2 \leftarrow \Theta_2 - \frac{\alpha}{m} \sum_{i=1}^{m} \frac{\partial F_2(x_i, \Theta_2)}{\partial \Theta_2}$$

 (for batch size $m$ and learning rate $\alpha$) is exactly equivalent to that for a stand-alone network $F_2$ with input $x$. Therefore, the input distribution properties that make training more efficient – such as having the same distribution between the training and test data – apply to training the sub-network as well. As such it is advantageous for the distribution of $x$ to remain fixed over time. Then, $\Theta_2$ does not have to readjust to compensate for the change in the distribution of $x$.

> (para tamanho de lote $m$ e taxa de aprendizado $\alpha$) é exatamente equivalente àquela para uma rede autônoma $F_2$ com entrada $x$. Portanto, as propriedades da distribuição de entrada que tornam o treinamento mais eficiente – como ter a mesma distribuição entre os dados de treinamento e de teste – aplicam-se também ao treinamento da sub-rede. Como tal, é vantajoso que a distribuição de $x$ permaneça fixa ao longo do tempo. Então, $\Theta_2$ não precisa se reajustar para compensar a mudança na distribuição de $x$.

Fixed distribution of inputs to a sub-network would have positive consequences for the layers outside the sub-network, as well. Consider a layer with a sigmoid activation function $z = g(Wu + b)$ where $u$ is the layer input, the weight matrix $W$ and bias vector $b$ are the layer parameters to be learned, and $g(x) = \frac{1}{1+\exp(-x)}$. As $|x|$ increases, $g'(x)$ tends to zero. This means that for all dimensions of $x = Wu+b$ except those with small absolute values, the gradient flowing down to $u$ will vanish and the model will train slowly. However, since $x$ is affected by $W, b$ and the parameters of all the layers below, changes to those parameters during training will likely move many dimensions of $x$ into the saturated regime of the nonlinearity and slow down the convergence. This effect is amplified as the network depth increases. In practice, the saturation problem and the resulting vanishing gradients are usually addressed by using Rectified Linear Units (Nair & Hinton, 2010) $\text{ReLU}(x) = \max(x, 0)$, careful initialization (Bengio & Glorot, 2010; Saxe et al., 2013), and small learning rates. If, however, we could ensure that the distribution of nonlinearity inputs remains more stable as the network trains, then the optimizer would be less likely to get stuck in the saturated regime, and the training would accelerate.

> Uma distribuição fixa de entradas para uma sub-rede teria consequências positivas também para as camadas fora da sub-rede. Considere uma camada com uma função de ativação sigmoide $z = g(Wu + b)$ onde $u$ é a entrada da camada, a matriz de pesos $W$ e o vetor de viés $b$ são os parâmetros da camada a serem aprendidos, e $g(x) = \frac{1}{1+\exp(-x)}$. À medida que $|x|$ aumenta, $g'(x)$ tende a zero. Isso significa que, para todas as dimensões de $x = Wu+b$, exceto aquelas com valores absolutos pequenos, o gradiente que flui para $u$ desaparecerá e o modelo treinará lentamente. No entanto, como $x$ é afetado por $W, b$ e pelos parâmetros de todas as camadas abaixo, as alterações nesses parâmetros durante o treinamento provavelmente moverão muitas dimensões de $x$ para o regime saturado da não linearidade e retardarão a convergência. Esse efeito é amplificado à medida que a profundidade da rede aumenta. Na prática, o problema de saturação e os gradientes desaparecidos resultantes são geralmente resolvidos usando Unidades Lineares Retificadas (Nair & Hinton, 2010) $\text{ReLU}(x) = \max(x, 0)$, inicialização cuidadosa (Bengio & Glorot, 2010; Saxe et al., 2013) e taxas de aprendizado pequenas. Se, no entanto, pudéssemos garantir que a distribuição das entradas de não linearidade permanecesse mais estável à medida que a rede treina, então o otimizador teria menos probabilidade de ficar preso no regime saturado, e o treinamento aceleraria.

We refer to the change in the distributions of internal nodes of a deep network, in the course of training, as Internal Covariate Shift. Eliminating it offers a promise of faster training. We propose a new mechanism, which we call Batch Normalization, that takes a step towards reducing internal covariate shift, and in doing so dramatically accelerates the training of deep neural nets. It accomplishes this via a normalization step that fixes the means and variances of layer inputs. Batch Normalization also has a beneficial effect on the gradient flow through the network, by reducing the dependence of gradients on the scale of the parameters or of their initial values. This allows us to use much higher learning rates without the risk of divergence. Furthermore, batch normalization regularizes the model and reduces the need for Dropout (Srivastava et al., 2014). Finally, Batch Normalization makes it possible to use saturating nonlinearities by preventing the network from getting stuck in the saturated modes.

> Referimo-nos à mudança nas distribuições dos nós internos de uma rede profunda, no decorrer do treinamento, como Mudança Interna de Covariável. Eliminá-la oferece a promessa de um treinamento mais rápido. Propomos um novo mecanismo, que chamamos de Normalização em Lote, que dá um passo em direção à redução da mudança interna de covariável e, ao fazê-lo, acelera drasticamente o treinamento de redes neurais profundas. Isso é realizado por meio de uma etapa de normalização que fixa as médias e variâncias das entradas das camadas. A Normalização em Lote também tem um efeito benéfico no fluxo de gradiente através da rede, reduzindo a dependência dos gradientes na escala dos parâmetros ou de seus valores iniciais. Isso nos permite usar taxas de aprendizado muito mais altas sem o risco de divergência. Além disso, a normalização em lote regulariza o modelo e reduz a necessidade de Dropout (Srivastava et al., 2014). Finalmente, a Normalização em Lote torna possível o uso de não linearidades saturantes, impedindo que a rede fique presa nos modos saturados.

In Sec. 4.2, we apply Batch Normalization to the best-performing ImageNet classification network, and show that we can match its performance using only 7% of the training steps, and can further exceed its accuracy by a substantial margin. Using an ensemble of such networks trained with Batch Normalization, we achieve the top-5 error rate that improves upon the best known results on ImageNet classification.

> Na Seção 4.2, aplicamos a Normalização em Lote à rede de classificação ImageNet de melhor desempenho e mostramos que podemos igualar seu desempenho usando apenas 7% das etapas de treinamento, e podemos exceder ainda mais sua precisão por uma margem substancial. Usando um conjunto dessas redes treinadas com Normalização em Lote, alcançamos a taxa de erro top-5 que melhora os melhores resultados conhecidos na classificação ImageNet.

## 2 Towards Reducing Internal Covariate Shift / 2 Em direção à redução da mudança interna de covariável

We define Internal Covariate Shift as the change in the distribution of network activations due to the change in network parameters during training. To improve the training, we seek to reduce the internal covariate shift. By fixing the distribution of the layer inputs $x$ as the training progresses, we expect to improve the training speed. It has been long known (LeCun et al., 1998b; Wiesler & Ney, 2011) that the network training converges faster if its inputs are whitened – i.e., linearly transformed to have zero means and unit variances, and decorrelated. As each layer observes the inputs produced by the layers below, it would be advantageous to achieve the same whitening of the inputs of each layer. By whitening the inputs to each layer, we would take a step towards achieving the fixed distributions of inputs that would remove the ill effects of the internal covariate shift.

> Definimos a Mudança Interna de Covariável como a mudança na distribuição das ativações da rede devido à mudança nos parâmetros da rede durante o treinamento. Para melhorar o treinamento, buscamos reduzir a mudança interna de covariável. Ao fixar a distribuição das entradas da camada $x$ à medida que o treinamento progride, esperamos melhorar a velocidade de treinamento. Sabe-se há muito tempo (LeCun et al., 1998b; Wiesler & Ney, 2011) que o treinamento da rede converge mais rapidamente se suas entradas forem branqueadas – isto é, transformadas linearmente para ter médias zero e variâncias unitárias, e descorrelacionadas. Como cada camada observa as entradas produzidas pelas camadas abaixo, seria vantajoso alcançar o mesmo branqueamento das entradas de cada camada. Ao branquear as entradas de cada camada, daríamos um passo em direção à obtenção das distribuições fixas de entradas que removeriam os efeitos nocivos da mudança interna de covariável.

We could consider whitening activations at every training step or at some interval, either by modifying the network directly or by changing the parameters of the optimization algorithm to depend on the network activation values (Wiesler et al., 2014; Raiko et al., 2012; Povey et al., 2014; Desjardins & Kavukcuoglu). However, if these modifications are interspersed with the optimization steps, then the gradient descent step may attempt to update the parameters in a way that requires the normalization to be updated, which reduces the effect of the gradient step. For example, consider a layer with the input $u$ that adds the learned bias $b$, and normalizes the result by subtracting the mean of the activation computed over the training data: $\hat{x} = x - E[x]$ where $x = u + b$, $\mathcal{X} = \{x_{1...N}\}$ is the set of values of $x$ over the training set, and 

> Poderíamos considerar o branqueamento das ativações a cada etapa de treinamento ou em algum intervalo, seja modificando a rede diretamente ou alterando os parâmetros do algoritmo de otimização para depender dos valores de ativação da rede (Wiesler et al., 2014; Raiko et al., 2012; Povey et al., 2014; Desjardins & Kavukcuoglu). No entanto, se essas modificações forem intercaladas com as etapas de otimização, a etapa de gradiente descendente pode tentar atualizar os parâmetros de uma maneira que exija que a normalização seja atualizada, o que reduz o efeito da etapa de gradiente. Por exemplo, considere uma camada com a entrada $u$ que adiciona o viés aprendido $b$, e normaliza o resultado subtraindo a média da ativação calculada sobre os dados de treinamento: $\hat{x} = x - E[x]$ onde $x = u + b$, $\mathcal{X} = \{x_{1...N}\}$ é o conjunto de valores de $x$ sobre o conjunto de treinamento, e

$$E[x] = \frac{1}{N} \sum_{i=1}^{N} x_i$$

. If a gradient descent step ignores the dependence of $E[x]$ on $b$, then it will update $b \leftarrow b + \Delta b$, where $\Delta b \propto -\partial\ell/\partial\hat{x}$. Then $u + (b + \Delta b) - E[u + (b + \Delta b)] = u + b - E[u + b]$. Thus, the combination of the update to $b$ and subsequent change in normalization led to no change in the output of the layer nor, consequently, the loss. As the training continues, $b$ will grow indefinitely while the loss remains fixed. This problem can get worse if the normalization not only centers but also scales the activations. We have observed this empirically in initial experiments, where the model blows up when the normalization parameters are computed outside the gradient descent step.

> . Se uma etapa de gradiente descendente ignora a dependência de $E[x]$ em $b$, então ela atualizará $b \leftarrow b + \Delta b$, onde $\Delta b \propto -\partial\ell/\partial\hat{x}$. Então $u + (b + \Delta b) - E[u + (b + \Delta b)] = u + b - E[u + b]$. Assim, a combinação da atualização para $b$ e a mudança subsequente na normalização não levou a nenhuma mudança na saída da camada nem, consequentemente, na perda. À medida que o treinamento continua, $b$ crescerá indefinidamente enquanto a perda permanece fixa. Esse problema pode piorar se a normalização não apenas centralizar, mas também escalar as ativações. Observamos isso empiricamente em experimentos iniciais, onde o modelo explode quando os parâmetros de normalização são calculados fora da etapa de gradiente descendente.

The issue with the above approach is that the gradient descent optimization does not take into account the fact that the normalization takes place. To address this issue, we would like to ensure that, for any parameter values, the network always produces activations with the desired distribution. Doing so would allow the gradient of the loss with respect to the model parameters to account for the normalization, and for its dependence on the model parameters $\Theta$. Let again $x$ be a layer input, treated as a vector, and $\mathcal{X}$ be the set of these inputs over the training data set. The normalization can then be written as a transformation

> O problema com a abordagem acima é que a otimização por gradiente descendente não leva em conta o fato de que a normalização ocorre. Para resolver esse problema, gostaríamos de garantir que, para quaisquer valores de parâmetros, a rede sempre produza ativações com a distribuição desejada. Fazer isso permitiria que o gradiente da perda em relação aos parâmetros do modelo levasse em conta a normalização e sua dependência dos parâmetros do modelo $\Theta$. Deixe novamente $x$ ser uma entrada de camada, tratada como um vetor, e $\mathcal{X}$ ser o conjunto dessas entradas sobre o conjunto de dados de treinamento. A normalização pode então ser escrita como uma transformação

$$\hat{x} = \text{Norm}(x, \mathcal{X})$$

which depends not only on the given training example $x$ but on all examples $\mathcal{X}$ – each of which depends on $\Theta$ if $x$ is generated by another layer. For backpropagation, we would need to compute the Jacobians $\frac{\partial\text{Norm}(x, \mathcal{X})}{\partial x}$ and $\frac{\partial\text{Norm}(x, \mathcal{X})}{\partial \mathcal{X}}$; ignoring the latter term would lead to the explosion described above. Within this framework, whitening the layer inputs is expensive, as it requires computing the covariance matrix $\text{Cov}[x] = E_{x \in \mathcal{X}}[xx^T] - E[x]E[x]^T$ and its inverse square root, to produce the whitened activations $\text{Cov}[x]^{-1/2}(x - E[x])$, as well as the derivatives of these transforms for backpropagation. This motivates us to seek an alternative that performs input normalization in a way that is differentiable and does not require the analysis of the entire training set after every parameter update.

> que depende não apenas do exemplo de treinamento dado $x$, mas de todos os exemplos $\mathcal{X}$ – cada um dos quais depende de $\Theta$ se $x$ for gerado por outra camada. Para a retropropagação, precisaríamos calcular os Jacobianos $\frac{\partial\text{Norm}(x, \mathcal{X})}{\partial x}$ e $\frac{\partial\text{Norm}(x, \mathcal{X})}{\partial \mathcal{X}}$; ignorar o último termo levaria à explosão descrita acima. Dentro desta estrutura, o branqueamento das entradas das camadas é dispendioso, pois requer o cálculo da matriz de covariância $\text{Cov}[x] = E_{x \in \mathcal{X}}[xx^T] - E[x]E[x]^T$ e sua raiz quadrada inversa, para produzir as ativações branqueadas $\text{Cov}[x]^{-1/2}(x - E[x])$, bem como as derivadas dessas transformações para a retropropagação. Isso nos motiva a buscar uma alternativa que realize a normalização de entrada de uma forma que seja diferenciável e não exija a análise de todo o conjunto de treinamento após cada atualização de parâmetro.

Some of the previous approaches (e.g. (Lyu & Simoncelli, 2008)) use statistics computed over a single training example, or, in the case of image networks, over different feature maps at a given location. However, this changes the representation ability of a network by discarding the absolute scale of activations. We want to a preserve the information in the network, by normalizing the activations in a training example relative to the statistics of the entire training data.

> Algumas das abordagens anteriores (por exemplo, (Lyu & Simoncelli, 2008)) utilizam estatísticas calculadas sobre um único exemplo de treinamento ou, no caso de redes de imagem, sobre diferentes mapas de características em uma determinada localização. No entanto, isso altera a capacidade de representação de uma rede ao descartar a escala absoluta das ativações. Queremos preservar a informação na rede, normalizando as ativações em um exemplo de treinamento em relação às estatísticas de todos os dados de treinamento.

## 3 Normalization via Mini-Batch Statistics / 3 Normalização via Estatísticas de Minilote

Since the full whitening of each layer’s inputs is costly and not everywhere differentiable, we make two necessary simplifications. The first is that instead of whitening the features in layer inputs and outputs jointly, we will normalize each scalar feature independently, by making it have the mean of zero and the variance of 1. For a layer with $d$-dimensional input $x = (x^{(1)} \dots x^{(d)})$, we will normalize each dimension

> Como o branqueamento completo das entradas de cada camada é custoso e não é diferenciável em todos os pontos, fazemos duas simplificações necessárias. A primeira é que, em vez de branquear as características nas entradas e saídas das camadas conjuntamente, normalizaremos cada característica escalar independentemente, fazendo com que ela tenha média zero e variância 1. Para uma camada com entrada de dimensão $d$ $x = (x^{(1)} \dots x^{(d)})$, normalizaremos cada dimensão

$$\hat{x}^{(k)} = \frac{x^{(k)} - E[x^{(k)}]}{\sqrt{\text{Var}[x^{(k)}]}}$$

where the expectation and variance are computed over the training data set. As shown in (LeCun et al., 1998b), such normalization speeds up convergence, even when the features are not decorrelated.

> onde a esperança e a variância são calculadas sobre o conjunto de dados de treinamento. Como mostrado em (LeCun et al., 1998b), tal normalização acelera a convergência, mesmo quando as características não estão descorrelacionadas.

Note that simply normalizing each input of a layer may change what the layer can represent. For instance, normalizing the inputs of a sigmoid would constrain them to the linear regime of the nonlinearity. To address this, we make sure that the transformation inserted in the network can represent the identity transform. To accomplish this, we introduce, for each activation $x^{(k)}$, a pair of parameters $\gamma^{(k)}, \beta^{(k)}$, which scale and shift the normalized value:

> Observe que simplesmente normalizar cada entrada de uma camada pode alterar o que a camada pode representar. Por exemplo, normalizar as entradas de uma sigmoide as restringiria ao regime linear da não linearidade. Para resolver isso, garantimos que a transformação inserida na rede possa representar a transformação identidade. Para realizar isso, introduzimos, para cada ativação $x^{(k)}$, um par de parâmetros $\gamma^{(k)}, \beta^{(k)}$, que escalam e deslocam o valor normalizado:

$$y^{(k)} = \gamma^{(k)}\hat{x}^{(k)} + \beta^{(k)}.$$

These parameters are learned along with the original model parameters, and restore the representation power of the network. Indeed, by setting $\gamma^{(k)} = \sqrt{\text{Var}[x^{(k)}]}$ and $\beta^{(k)} = E[x^{(k)}]$, we could recover the original activations, if that were the optimal thing to do.

> Esses parâmetros são aprendidos juntamente com os parâmetros originais do modelo e restauram o poder de representação da rede. De fato, ao definir $\gamma^{(k)} = \sqrt{\text{Var}[x^{(k)}]}$ e $\beta^{(k)} = E[x^{(k)}]$, poderíamos recuperar as ativações originais, se essa fosse a melhor coisa a se fazer.

In the batch setting where each training step is based on the entire training set, we would use the whole set to normalize activations. However, this is impractical when using stochastic optimization. Therefore, we make the second simplification: since we use mini-batches in stochastic gradient training, each mini-batch produces estimates of the mean and variance of each activation. This way, the statistics used for normalization can fully participate in the gradient backpropagation. Note that the use of mini-batches is enabled by computation of per-dimension variances rather than joint covariances; in the joint case, regularization would be required since the mini-batch size is likely to be smaller than the number of activations being whitened, resulting in singular covariance matrices.

> No cenário de lote, onde cada passo de treinamento é baseado em todo o conjunto de treinamento, usaríamos o conjunto completo para normalizar as ativações. No entanto, isso é impraticável ao usar otimização estocástica. Portanto, fazemos a segunda simplificação: como usamos minilotes no treinamento por gradiente estocástico, cada minilote produz estimativas da média e da variância de cada ativação. Dessa forma, as estatísticas usadas para a normalização podem participar plenamente da retropropagação do gradiente. Note que o uso de minilotes é viabilizado pelo cálculo de variâncias por dimensão, em vez de covariâncias conjuntas; no caso conjunto, seria necessária regularização, uma vez que o tamanho do minilote provavelmente seria menor que o número de ativações sendo branqueadas, resultando em matrizes de covariância singulares.

Consider a mini-batch $B$ of size $m$. Since the normalization is applied to each activation independently, let us focus on a particular activation $x^{(k)}$ and omit $k$ for clarity. We have $m$ values of this activation in the mini-batch, $B = \{x_{1...m}\}$. Let the normalized values be $\hat{x}_{1...m}$, and their linear transformations be $y_{1...m}$. We refer to the transform $\text{BN}_{\gamma,\beta} : x_{1...m} \rightarrow y_{1...m}$ as the Batch Normalizing Transform. We present the BN Transform in Algorithm 1. In the algorithm, $\epsilon$ is a constant added to the mini-batch variance for numerical stability.

> Considere um minilote $B$ de tamanho $m$. Como a normalização é aplicada a cada ativação independentemente, vamos focar em uma ativação específica $x^{(k)}$ e omitir $k$ por clareza. Temos $m$ valores dessa ativação no minilote, $B = \{x_{1...m}\}$. Sejam os valores normalizados $\hat{x}_{1...m}$ e suas transformações lineares $y_{1...m}$. Referimo-nos à transformação $\text{BN}_{\gamma,\beta} : x_{1...m} \rightarrow y_{1...m}$ como a Transformação de Normalização em Lote. Apresentamos a Transformação BN no Algoritmo 1. No algoritmo, $\epsilon$ é uma constante adicionada à variância do minilote para estabilidade numérica.

> **Input:** Values of $x$ over a mini-batch: $B = \{x_{1...m}\}$; Parameters to be learned: $\gamma, \beta$
> **Output:** $\{y_i = \text{BN}_{\gamma,\beta}(x_i)\}$
>
> **

> **Entrada:** Valores de $x$ sobre um minilote: $B = \{x_{1...m}\}$; Parâmetros a serem aprendidos: $\gamma, \beta$
> **Saída:** $\{y_i = \text{BN}_{\gamma,\beta}(x_i)\}$
>
> **

$$\mu_B \leftarrow \frac{1}{m} \sum_{i=1}^{m} x_i$$

** // mini-batch mean

> ** // média do minilote

>
> **

$$\sigma^2_B \leftarrow \frac{1}{m} \sum_{i=1}^{m} (x_i - \mu_B)^2$$

** // mini-batch variance

> ** // variância do minilote

>
> **$\hat{x}_i \leftarrow \frac{x_i - \mu_B}{\sqrt{\sigma^2_B + \epsilon}}$** // normalize
>
> **$y_i \leftarrow \gamma\hat{x}_i + \beta \equiv \text{BN}_{\gamma,\beta}(x_i)$** // scale and shift
>
> **Algorithm 1:** Batch Normalizing Transform, applied to activation $x$ over a mini-batch.

> **$\hat{x}_i \leftarrow \frac{x_i - \mu_B}{\sqrt{\sigma^2_B + \epsilon}}$** // normalizar
>
> **$y_i \leftarrow \gamma\hat{x}_i + \beta \equiv \text{BN}_{\gamma,\beta}(x_i)$** // escalar e deslocar
>
> **Algoritmo 1:** Transformação de Normalização em Lote, aplicada à ativação $x$ sobre um minilote.

The BN transform can be added to a network to manipulate any activation. In the notation $y = \text{BN}_{\gamma,\beta}(x)$, we indicate that the parameters $\gamma$ and $\beta$ are to be learned, but it should be noted that the BN transform does not independently process the activation in each training example. Rather, $\text{BN}_{\gamma,\beta}(x)$ depends both on the training example and the other examples in the mini-batch. The scaled and shifted values $y$ are passed to other network layers. The normalized activations $\hat{x}$ are internal to our transformation, but their presence is crucial. The distributions of values of any $\hat{x}$ has the expected value of 0 and the variance of 1, as long as the elements of each mini-batch are sampled from the same distribution, and if we neglect $\epsilon$. This can be seen by observing that 

> A transformação BN pode ser adicionada a uma rede para manipular qualquer ativação. Na notação $y = \text{BN}_{\gamma,\beta}(x)$, indicamos que os parâmetros $\gamma$ e $\beta$ devem ser aprendidos, mas deve-se notar que a transformação BN não processa a ativação de forma independente em cada exemplo de treinamento. Em vez disso, $\text{BN}_{\gamma,\beta}(x)$ depende tanto do exemplo de treinamento quanto dos outros exemplos no minilote. Os valores escalados e deslocados $y$ são passados para outras camadas da rede. As ativações normalizadas $\hat{x}$ são internas à nossa transformação, mas sua presença é crucial. As distribuições dos valores de qualquer $\hat{x}$ têm valor esperado de 0 e variância de 1, desde que os elementos de cada minilote sejam amostrados da mesma distribuição, e se negligenciarmos $\epsilon$. Isso pode ser visto observando que

$$\frac{1}{m} \sum_{i=1}^{m} \hat{x}_i = 0$$

 and 

> e

$$\frac{1}{m} \sum_{i=1}^{m} \hat{x}_i^2 = 1$$

, and taking expectations. Each normalized activation $\hat{x}^{(k)}$ can be viewed as an input to a sub-network composed of the linear transform $y^{(k)} = \gamma^{(k)}\hat{x}^{(k)} + \beta^{(k)}$, followed by the other processing done by the original network. These sub-network inputs all have fixed means and variances, and although the joint distribution of these normalized $\hat{x}^{(k)}$ can change over the course of training, we expect that the introduction of normalized inputs accelerates the training of the sub-network and, consequently, the network as a whole.

> , e tomando as esperanças. Cada ativação normalizada $\hat{x}^{(k)}$ pode ser vista como uma entrada para uma sub-rede composta pela transformação linear $y^{(k)} = \gamma^{(k)}\hat{x}^{(k)} + \beta^{(k)}$, seguida pelo outro processamento realizado pela rede original. Essas entradas da sub-rede possuem médias e variâncias fixas e, embora a distribuição conjunta dessas $\hat{x}^{(k)}$ normalizadas possa mudar ao longo do treinamento, esperamos que a introdução de entradas normalizadas acelere o treinamento da sub-rede e, consequentemente, da rede como um todo.

During training we need to backpropagate the gradient of loss $\ell$ through this transformation, as well as compute the gradients with respect to the parameters of the BN transform. We use chain rule, as follows (before simplification):

> Durante o treinamento, precisamos retropropagar o gradiente da perda $\ell$ através desta transformação, bem como calcular os gradientes em relação aos parâmetros da transformação BN. Usamos a regra da cadeia, como segue (antes da simplificação):

$$\frac{\partial\ell}{\partial\hat{x}_i} = \frac{\partial\ell}{\partial y_i} \cdot \gamma$$

$$\frac{\partial\ell}{\partial\sigma^2_B} = \sum_{i=1}^{m} \frac{\partial\ell}{\partial\hat{x}_i} \cdot (x_i - \mu_B) \cdot -\frac{1}{2}(\sigma^2_B + \epsilon)^{-3/2}$$

$$\frac{\partial\ell}{\partial\mu_B} = \left( \sum_{i=1}^{m} \frac{\partial\ell}{\partial\hat{x}_i} \cdot \frac{-1}{\sqrt{\sigma^2_B+\epsilon}} \right) + \frac{\partial\ell}{\partial\sigma^2_B} \cdot \frac{\sum_{i=1}^{m} -2(x_i-\mu_B)}{m}$$

$$\frac{\partial\ell}{\partial x_i} = \frac{\partial\ell}{\partial\hat{x}_i} \cdot \frac{1}{\sqrt{\sigma^2_B+\epsilon}} + \frac{\partial\ell}{\partial\sigma^2_B} \cdot \frac{2(x_i-\mu_B)}{m} + \frac{\partial\ell}{\partial\mu_B} \cdot \frac{1}{m}$$

$$\frac{\partial\ell}{\partial\gamma} = \sum_{i=1}^{m} \frac{\partial\ell}{\partial y_i} \cdot \hat{x}_i$$

$$\frac{\partial\ell}{\partial\beta} = \sum_{i=1}^{m} \frac{\partial\ell}{\partial y_i}$$

Thus, BN transform is a differentiable transformation that introduces normalized activations into the network. This ensures that as the model is training, layers can continue learning on input distributions that exhibit less internal covariate shift, thus accelerating the training. Furthermore, the learned affine transform applied to these normalized activations allows the BN transform to represent the identity transformation and preserves the network capacity.

> Portanto, a transformação BN é uma transformação diferenciável que introduz ativações normalizadas na rede. Isso garante que, à medida que o modelo é treinado, as camadas possam continuar aprendendo sobre distribuições de entrada que exibem menos mudança interna de covariável, acelerando assim o treinamento. Além disso, a transformação afim aprendida aplicada a essas ativações normalizadas permite que a transformação BN represente a transformação de identidade e preserve a capacidade da rede.

## 3.1 Training and Inference with Batch-Normalized Networks / 3.1 Treinamento e Inferência com Redes Normalizadas em Lote

To Batch-Normalize a network, we specify a subset of activations and insert the BN transform for each of them, according to Alg. 1. Any layer that previously received $x$ as the input, now receives $\text{BN}(x)$. A model employing Batch Normalization can be trained using batch gradient descent, or Stochastic Gradient Descent with a mini-batch size $m > 1$, or with any of its variants such as Adagrad (Duchi et al., 2011). The normalization of activations that depends on the mini-batch allows efficient training, but is neither necessary nor desirable during inference; we want the output to depend only on the input, deterministically. For this, once the network has been trained, we use the normalization

> Para normalizar em lote uma rede, especificamos um subconjunto de ativações e inserimos a transformação BN para cada uma delas, de acordo com o Alg. 1. Qualquer camada que anteriormente recebia $x$ como entrada agora recebe $\text{BN}(x)$. Um modelo que emprega a Normalização em Lote pode ser treinado usando o gradiente descendente em lote, ou o Gradiente Descendente Estocástico com um tamanho de minilote $m > 1$, ou com qualquer uma de suas variantes, como Adagrad (Duchi et al., 2011). A normalização de ativações que depende do minilote permite um treinamento eficiente, mas não é nem necessária nem desejável durante a inferência; queremos que a saída dependa apenas da entrada, de forma determinística. Para isso, uma vez que a rede tenha sido treinada, usamos a normalização

$$\hat{x} = \frac{x - E[x]}{\sqrt{\text{Var}[x] + \epsilon}}$$

using the population, rather than mini-batch, statistics. Neglecting $\epsilon$, these normalized activations have the same mean 0 and variance 1 as during training. We use the unbiased variance estimate $\text{Var}[x] = \frac{m}{m-1} \cdot E_B[\sigma^2_B]$, where the expectation is over training mini-batches of size $m$ and $\sigma^2_B$ are their sample variances. Using moving averages instead, we can track the accuracy of a model as it trains. Since the means and variances are fixed during inference, the normalization is simply a linear transform applied to each activation. It may further be composed with the scaling by $\gamma$ and shift by $\beta$, to yield a single linear transform that replaces $\text{BN}(x)$. Algorithm 2 summarizes the procedure for training batch-normalized networks.

> usando as estatísticas da população, em vez do minilote. Desconsiderando $\epsilon$, essas ativações normalizadas têm a mesma média 0 e variância 1 que durante o treinamento. Usamos a estimativa de variância não viciada $\text{Var}[x] = \frac{m}{m-1} \cdot E_B[\sigma^2_B]$, onde a esperança é calculada sobre os minilotes de treinamento de tamanho $m$ e $\sigma^2_B$ são suas variâncias amostrais. Em vez disso, usando médias móveis, podemos acompanhar a precisão de um modelo à medida que ele é treinado. Como as médias e variâncias são fixas durante a inferência, a normalização é simplesmente uma transformação linear aplicada a cada ativação. Ela pode ainda ser composta com o dimensionamento por $\gamma$ e o deslocamento por $\beta$, para resultar em uma única transformação linear que substitui $\text{BN}(x)$. O Algoritmo 2 resume o procedimento para treinar redes normalizadas em lote.

> **Input:** Network $N$ with trainable parameters $\Theta$; subset of activations $\{x^{(k)}\}_{k=1}^K$
> **Output:** Batch-normalized network for inference, $N^{\text{inf}}_{\text{BN}}$
>
> **1:** $N^{\text{tr}}_{\text{BN}} \leftarrow N$ // Training BN network
>
> **2:** **for** $k = 1 \dots K$ **do**
>
> **3:** Add transformation $y^{(k)} = \text{BN}_{\gamma^{(k)}, \beta^{(k)}}(x^{(k)})$ to $N^{\text{tr}}_{\text{BN}}$ (Alg. 1)
>
> **4:** Modify each layer in $N^{\text{tr}}_{\text{BN}}$ with input $x^{(k)}$ to take $y^{(k)}$ instead
>
> **5:** **end for**
>
> **6:** Train $N^{\text{tr}}_{\text{BN}}$ to optimize the parameters $\Theta \cup \{\gamma^{(k)}, \beta^{(k)}\}_{k=1}^K$
>
> **7:** $N^{\text{inf}}_{\text{BN}} \leftarrow N^{\text{tr}}_{\text{BN}}$ // Inference BN network with frozen parameters
>
> **8:** **for** $k = 1 \dots K$ **do**
>
> **9:** // For clarity, $x \equiv x^{(k)}, \gamma \equiv \gamma^{(k)}, \mu_B \equiv \mu^{(k)}_B$, etc.
>
> **10:** Process multiple training mini-batches $B$, each of size $m$, and average over them:
> $E[x] \leftarrow E_B[\mu_B]$
> $\text{Var}[x] \leftarrow \frac{m}{m-1} E_B[\sigma^2_B]$
>
> **11:** In $N^{\text{inf}}_{\text{BN}}$, replace the transform $y = \text{BN}_{\gamma,\beta}(x)$ with $y = \frac{\gamma}{\sqrt{\text{Var}[x]+\epsilon}} \cdot x + (\beta - \frac{\gamma E[x]}{\sqrt{\text{Var}[x]+\epsilon}})$
>
> **12:** **end for**
>
> **Algorithm 2:** Training a Batch-Normalized Network

> **Entrada:** Rede $N$ com parâmetros treináveis $\Theta$; subconjunto de ativações $\{x^{(k)}\}_{k=1}^K$
> **Saída:** Rede normalizada em lote para inferência, $N^{\text{inf}}_{\text{BN}}$
>
> **1:** $N^{\text{tr}}_{\text{BN}} \leftarrow N$ // Treinando a rede BN
>
> **2:** **for** $k = 1 \dots K$ **do**
>
> **3:** Adicionar a transformação $y^{(k)} = \text{BN}_{\gamma^{(k)}, \beta^{(k)}}(x^{(k)})$ a $N^{\text{tr}}_{\text{BN}}$ (Alg. 1)
>
> **4:** Modificar cada camada em $N^{\text{tr}}_{\text{BN}}$ com entrada $x^{(k)}$ para receber $y^{(k)}$ em vez disso
>
> **5:** **end for**
>
> **6:** Treinar $N^{\text{tr}}_{\text{BN}}$ para otimizar os parâmetros $\Theta \cup \{\gamma^{(k)}, \beta^{(k)}\}_{k=1}^K$
>
> **7:** $N^{\text{inf}}_{\text{BN}} \leftarrow N^{\text{tr}}_{\text{BN}}$ // Rede BN de inferência com parâmetros congelados
>
> **8:** **for** $k = 1 \dots K$ **do**
>
> **9:** // Para maior clareza, $x \equiv x^{(k)}, \gamma \equiv \gamma^{(k)}, \mu_B \equiv \mu^{(k)}_B$, etc.
>
> **10:** Processar múltiplos minilotes de treinamento $B$, cada um de tamanho $m$, e tirar a média deles:
> $E[x] \leftarrow E_B[\mu_B]$
> $\text{Var}[x] \leftarrow \frac{m}{m-1} E_B[\sigma^2_B]$
>
> **11:** Em $N^{\text{inf}}_{\text{BN}}$, substituir a transformação $y = \text{BN}_{\gamma,\beta}(x)$ por $y = \frac{\gamma}{\sqrt{\text{Var}[x]+\epsilon}} \cdot x + (\beta - \frac{\gamma E[x]}{\sqrt{\text{Var}[x]+\epsilon}})$
>
> **12:** **end for**
>
> **Algoritmo 2:** Treinamento de uma Rede Normalizada em Lote

## 3.2 Batch-Normalized Convolutional Networks / 3.2 Redes Convolucionais Normalizadas em Lote

Batch Normalization can be applied to any set of activations in the network. Here, we focus on transforms that consist of an affine transformation followed by an element-wise nonlinearity:

> A Normalização em Lote pode ser aplicada a qualquer conjunto de ativações na rede. Aqui, focamos em transformações que consistem em uma transformação afim seguida por uma não linearidade elemento a elemento:

$$z = g(Wu + b)$$

where $W$ and $b$ are learned parameters of the model, and $g(\cdot)$ is the nonlinearity such as sigmoid or ReLU. This formulation covers both fully-connected and convolutional layers. We add the BN transform immediately before the nonlinearity, by normalizing $x = Wu + b$. We could have also normalized the layer inputs $u$, but since $u$ is likely the output of another nonlinearity, the shape of its distribution is likely to change during training, and constraining its first and second moments would not eliminate the covariate shift. In contrast, $Wu + b$ is more likely to have a symmetric, non-sparse distribution, that is “more Gaussian” (Hyvärinen & Oja, 2000); normalizing it is likely to produce activations with a stable distribution.

> onde $W$ e $b$ são parâmetros aprendidos do modelo, e $g(\cdot)$ é a não linearidade, como a sigmoide ou ReLU. Esta formulação abrange tanto camadas totalmente conectadas quanto convolucionais. Adicionamos a transformação BN imediatamente antes da não linearidade, normalizando $x = Wu + b$. Poderíamos também ter normalizado as entradas das camadas $u$, mas como $u$ é provavelmente a saída de outra não linearidade, o formato de sua distribuição provavelmente mudará durante o treinamento, e restringir seus primeiro e segundo momentos não eliminaria a mudança de covariável. Em contraste, $Wu + b$ tem maior probabilidade de apresentar uma distribuição simétrica e não esparsa, que seja "mais gaussiana" (Hyvärinen & Oja, 2000); normalizá-la provavelmente produzirá ativações com uma distribuição estável.

Note that, since we normalize $Wu+b$, the bias $b$ can be ignored since its effect will be canceled by the subsequent mean subtraction (the role of the bias is subsumed by $\beta$ in Alg. 1). Thus, $z = g(Wu + b)$ is replaced with

> Note que, como normalizamos $Wu+b$, o viés $b$ pode ser ignorado, pois seu efeito será cancelado pela subsequente subtração da média (o papel do viés é subsumido por $\beta$ no Alg. 1). Assim, $z = g(Wu + b)$ é substituído por

$$z = g(\text{BN}(Wu))$$

where the BN transform is applied independently to each dimension of $x = Wu$, with a separate pair of learned parameters $\gamma^{(k)}, \beta^{(k)}$ per dimension.

> onde a transformação BN é aplicada independentemente a cada dimensão de $x = Wu$, com um par separado de parâmetros aprendidos $\gamma^{(k)}, \beta^{(k)}$ por dimensão.

For convolutional layers, we additionally want the normalization to obey the convolutional property – so that different elements of the same feature map, at different locations, are normalized in the same way. To achieve this, we jointly normalize all the activations in a mini-batch, over all locations. In Alg. 1, we let $B$ be the set of all values in a feature map across both the elements of a mini-batch and spatial locations – so for a mini-batch of size $m$ and feature maps of size $p \times q$, we use the effective mini-batch of size $m' = |B| = m \cdot pq$. We learn a pair of parameters $\gamma^{(k)}$ and $\beta^{(k)}$ per feature map, rather than per activation. Alg. 2 is modified similarly, so that during inference the BN transform applies the same linear transformation to each activation in a given feature map.

> Para camadas convolucionais, queremos adicionalmente que a normalização obedeça à propriedade convolucional – para que diferentes elementos do mesmo mapa de características, em diferentes localizações, sejam normalizados da mesma forma. Para conseguir isso, normalizamos conjuntamente todas as ativações em um minilote, em todas as localizações. No Alg. 1, fazemos com que $B$ seja o conjunto de todos os valores em um mapa de características através tanto dos elementos de um minilote quanto das localizações espaciais – portanto, para um minilote de tamanho $m$ e mapas de características de tamanho $p \times q$, usamos o minilote efetivo de tamanho $m' = |B| = m \cdot pq$. Aprendemos um par de parâmetros $\gamma^{(k)}$ e $\beta^{(k)}$ por mapa de características, em vez de por ativação. O Alg. 2 é modificado de maneira semelhante, para que durante a inferência a transformação BN aplique a mesma transformação linear a cada ativação em um dado mapa de características.

## 3.3 Batch Normalization enables higher learning rates / 3.3 A Normalização em Lote permite taxas de aprendizado mais altas

In traditional deep networks, too-high learning rate may result in the gradients that explode or vanish, as well as getting stuck in poor local minima. Batch Normalization helps address these issues. By normalizing activations throughout the network, it prevents small changes to the parameters from amplifying into larger and suboptimal changes in activations in gradients; for instance, it prevents the training from getting stuck in the saturated regimes of nonlinearities.

> Em redes profundas tradicionais, uma taxa de aprendizado excessivamente alta pode resultar em gradientes que explodem ou desvanecem, bem como fazer com que o modelo fique preso em mínimos locais ruins. A Normalização em Lote ajuda a resolver esses problemas. Ao normalizar as ativações ao longo da rede, ela evita que pequenas alterações nos parâmetros se ampliem em mudanças maiores e subótimas nas ativações dos gradientes; por exemplo, ela impede que o treinamento fique preso nos regimes saturados de não linearidades.

Batch Normalization also makes training more resilient to the parameter scale. Normally, large learning rates may increase the scale of layer parameters, which then amplify the gradient during backpropagation and lead to the model explosion. However, with Batch Normalization, backpropagation through a layer is unaffected by the scale of its parameters. Indeed, for a scalar $a$,

> A Normalização em Lote também torna o treinamento mais resiliente à escala dos parâmetros. Normalmente, taxas de aprendizado grandes podem aumentar a escala dos parâmetros das camadas, o que então amplifica o gradiente durante a retropropagação e leva à explosão do modelo. No entanto, com a Normalização em Lote, a retropropagação através de uma camada não é afetada pela escala de seus parâmetros. De fato, para um escalar $a$,

$$\text{BN}(Wu) = \text{BN}((aW)u)$$

and we can show that

> e podemos mostrar que

$$\frac{\partial\text{BN}((aW)u)}{\partial u} = \frac{\partial\text{BN}(Wu)}{\partial u}$$

$$\frac{\partial\text{BN}((aW)u)}{\partial (aW)} = \frac{1}{a} \cdot \frac{\partial\text{BN}(Wu)}{\partial W}$$

The scale does not affect the layer Jacobian nor, consequently, the gradient propagation. Moreover, larger weights lead to smaller gradients, and Batch Normalization will stabilize the parameter growth.

> A escala não afeta o Jacobiano da camada nem, consequentemente, a propagação do gradiente. Além disso, pesos maiores levam a gradientes menores, e a Normalização em Lote estabilizará o crescimento dos parâmetros.

We further conjecture that Batch Normalization may lead the layer Jacobians to have singular values close to 1, which is known to be beneficial for training (Saxe et al., 2013). Consider two consecutive layers with normalized inputs, and the transformation between these normalized vectors: $\hat{z} = F(\hat{x})$. If we assume that $\hat{x}$ and $\hat{z}$ are Gaussian and uncorrelated, and that $F(\hat{x}) \approx J\hat{x}$ is a linear transformation for the given model parameters, then both $\hat{x}$ and $\hat{z}$ have unit covariances, and $I = \text{Cov}[\hat{z}] = J\text{Cov}[\hat{x}]J^T = JJ^T$. Thus, $JJ^T = I$, and so all singular values of $J$ are equal to 1, which preserves the gradient magnitudes during backpropagation. In reality, the transformation is not linear, and the normalized values are not guaranteed to be Gaussian nor independent, but we nevertheless expect Batch Normalization to help make gradient propagation better behaved. The precise effect of Batch Normalization on gradient propagation remains an area of further study.

> Ainda conjecturamos que a Normalização em Lote pode fazer com que os Jacobianos das camadas tenham valores singulares próximos de 1, o que é conhecido por ser benéfico para o treinamento (Saxe et al., 2013). Considere duas camadas consecutivas com entradas normalizadas e a transformação entre esses vetores normalizados: $\hat{z} = F(\hat{x})$. Se assumirmos que $\hat{x}$ e $\hat{z}$ são gaussianas e não correlacionadas, e que $F(\hat{x}) \approx J\hat{x}$ é uma transformação linear para os parâmetros do modelo dados, então tanto $\hat{x}$ quanto $\hat{z}$ possuem covariâncias unitárias, e $I = \text{Cov}[\hat{z}] = J\text{Cov}[\hat{x}]J^T = JJ^T$. Assim, $JJ^T = I$, e portanto todos os valores singulares de $J$ são iguais a 1, o que preserva as magnitudes dos gradientes durante a retropropagação. Na realidade, a transformação não é linear, e os valores normalizados não têm garantia de serem gaussianos nem independentes, mas, ainda assim, esperamos que a Normalização em Lote ajude a tornar a propagação do gradiente mais bem comportada. O efeito preciso da Normalização em Lote sobre a propagação do gradiente continua sendo uma área de estudo futuro.

## 3.4 Batch Normalization regularizes the model / 3.4 A Normalização em Lote regulariza o modelo

When training with Batch Normalization, a training example is seen in conjunction with other examples in the mini-batch, and the training network no longer producing deterministic values for a given training example. In our experiments, we found this effect to be advantageous to the generalization of the network. Whereas Dropout (Srivastava et al., 2014) is typically used to reduce overfitting, in a batch-normalized network we found that it can be either removed or reduced in strength.

> Ao treinar com Normalização em Lote, um exemplo de treinamento é visto em conjunto com outros exemplos no minilote, e a rede de treinamento deixa de produzir valores determinísticos para um dado exemplo de treinamento. Em nossos experimentos, constatamos que esse efeito é vantajoso para a generalização da rede. Enquanto o Dropout (Srivastava et al., 2014) é tipicamente utilizado para reduzir o sobreajuste (*overfitting*), em uma rede normalizada em lote observamos que ele pode ser removido ou ter sua intensidade reduzida.

## 4 Experiments / 4 Experimentos

## 4.1 Activations over time / 4.1 Ativações ao longo do tempo

To verify the effects of internal covariate shift on training, and the ability of Batch Normalization to combat it, we considered the problem of predicting the digit class on the MNIST dataset (LeCun et al., 1998a). We used a very simple network, with a 28x28 binary image as input, and

> Para verificar os efeitos da mudança interna de covariável no treinamento, bem como a capacidade da Normalização em Lote de combatê-la, consideramos o problema de predição da classe de dígitos no conjunto de dados MNIST (LeCun et al., 1998a). Utilizamos uma rede muito simples, tendo uma imagem binária de 28x28 como entrada, e
