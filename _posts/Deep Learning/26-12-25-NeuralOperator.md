---
layout: post
gh-repo: johnjaejunlee95/kr
gh-badge: [star, follow]
comments: true
author: johnjaejunlee95
title: "[개념설명] Neural Operator"
date: "2026-12-25"
permalink: /NeuralOperator/
description: ""
categories: [Deep Learning, Neural Operator, Operator Learning]
tags: [Neural Operator, Branch Network, Trunk Network, Fourier Transforms, DeepONet, FNO]
hits: true
toc: true
use_math: true
author_profile: true
published: true
sidebar:
  nav: "docs"

---


**TL;DR:** Neural Operator에 대해서 개념 및 수식 등을 통해 살펴보고, 이를 어떻게 model로 구현했는지 알아보도록 하겠습니다.

## Opening (Hook)

최근에 AI 모델들이 굉장히 빠르게 성장하면서 다양한 분야에 접목되기 시작했습니다.
예를들어, 최근에 OpenAI나 Anthropic에서는 Navier–Stokes equations나 Riemann hypothesis와 같은 수학적 난제들의 증명에 도전하기 시작했고, 심지어 새로운 이론들을 내보이기 시작했습니다.
이런 현상들을 보면 단순히 AI모델이 우리의 일을 도와주는 것이 아니라, 근본적인 학문까지 영향을 미치고 있습니다.

저는 이런 모습들을 보면서 AI 자체를 연구하는 것도 의미가 있지만, 이제는 AI로 실제 문제를 해결하고 이를 학문적으로 뒷받침할 토대를 만드는 일이 더 중요해지지 않나 하는 생각이 들었습니다.
그러면서 자연스럽게 AI4Science 분야에 관심을 갖게 되었고, 최근에는 좀 더 deep하게 공부를 하기 시작했습니다.
그러던 와중에, 이전에는 이름만 알았던 Neural Operator에 대해서 좀 더 공부를 하고 있습니다.

마침 이래저래해서, 저도 좀 더 공부를 하면서 기록도 남기면 좋겠다는 생각에 포스팅하게 됐습니다.
그렇다면 과연 science분야에서 2020년부터 대두되기 시작한 Neural Operator가 뭔지, 동작 방식이 무엇인지 등에 대해서 살펴보도록 하겠습니다.


## The Blind Spot of Conventional Deep Learning

Neural Operator의 개념을 보기 이전에 deep learning의 동작 원리에 대해서 간단히 살펴봐야 합니다. 
제가 이전 post에서도 몇번 언급했듯이 deep learning model은 결국 black-box형태의 non-linear function으로 이해할 수 있습니다. 
이를 대변하는 가장 큰 특징 중 하나는 vector-to-vector 형태라는 것입니다.
즉, classification task라면 특정 label에 대한 one-hot-vector, generation task라면 어떤 image나 sentence를 나타내는 vector (RGB, token 등), retrieval task라면 feature vector의 형태로 볼 수 있습니다.
여기에서 가장 큰 부분은 이러한 vector 표현을 포함한 모든 과정이 data 기반이라는 것입니다.
좀 더 쉽게 얘기하면, 기존 deep learning model을 학습하는 방식은 (방대한) data를 모아 data의 특징 및 pattern에 대해서 학습하는게 주류였습니다.

그런데 여기에 큰 맹점이 하나 있는데, 세상은 항상 data를 통해서만 동작하지 않는다는 것입니다.
우리가 모르는 beyond가 존재하기도 하고, 때로는 어떤 time step $t$의 변화에 맞춰 특정 수식을 따라 동작하기도 합니다.
이 문제가 제일 도드라지는 field가 science 쪽입니다.
일례로, Navier–Stokes equation(아직 증명 검증은 진행 중이지만...)이 다루는 유체역학 관점에서 봤을 때, $t$에 따른 움직임을 일일이 data 기반으로 학습시키기는 굉장히 어렵습니다.
이유는 몇 가지가 있겠지만, 일단 움직임 자체가 continuous하기 때문에 이를 고정된 grid의 finite한 vector로 쪼개어 학습해야 하고, 그러다 보면 resolution이나 시간 간격($\Delta t$)이 달라졌을 때 기존 model로는 일반화하는 데 한계가 큽니다.
또한, 초기 조건이나 물리 parameter가 바뀔 때마다 시뮬레이션으로 정답 data($\mathbf{y}$)를 일일이 생성해서 학습시키기에는 비용이 너무 크다는 문제도 있습니다.

이 때 등장한 개념이 **`Neural Operator`** 입니다. 

## What is Neural Operator?

단도직입적으로 말씀드리자면, 앞서 살펴본 기존 deep learning model이 유한 차원의 **`vector-to-vector`** mapping을 학습했다면, Neural Operator는 무한 차원 함수 공간 사이의 **`function-to-function`** mapping을 학습하는 접근입니다.
여기서 Operator라는 용어가 다소 낯설게 느껴질 수 있는데, 우리가 잘 아는 function과 비교해 보면 금방 아실 수 있습니다.
일반적인 function이 숫자나 vector를 입력받아 또 다른 숫자나 vector를 출력한다면, operator는 **함수 자체를 입력받아 새로운 함수를 출력하는 변환**을 의미합니다.
대표적으로는 미분($\frac{d}{dx}$)이나 적분($\int$), 혹은 Fourier transform 같은 것들이 모두 operator에 해당합니다.

이를 *그나마* 제일 쉽게 설명할 수 있는 예시가 PDE와 같은 문제입니다. 
이 operator를 PDE와 같은 문제에 대입을 해보면, 초기 상태나 물리 조건을 나타내는 함수 $a(x)$를 넣었을 때 시간 $t$ 이후의 상태(해)를 나타내는 함수 $u(x)$를 내놓는 과정 자체가 하나의 operator인 셈이고, Neural Operator는 바로 이 mapping을 neural network로 근사하는 것입니다
(e.g., $a(x) \;\rightarrow \mathcal{G}_\theta \rightarrow \; u(x)$). 
이렇게 고정된 grid 위의 vector가 아니라 function space 자체의 관계를 학습하기 때문에, resolution이나 시간 간격이 바뀌어도 비교적 자유롭게 대응할 수 있고(discretization-invariant), 새로운 초기 조건이 들어오더라도 매번 새롭게 initialization할 필요없이 빠르게 해를 예측할 수 있습니다.

### Formulation of Neural Operator

이제 위에서 다룬 직관을 바탕으로 Neural Operator의 문제 설정을 수식적으로 정리해 보겠습니다. (해당 section에서의 설명은 [Neural Operator: Learning Maps Between Function Spaces With Applications to PDEs](https://www.jmlr.org/papers/volume24/21-1524/21-1524.pdf) 논문을 기반으로 작성했습니다.)

#### Notation

먼저 infinite-dimensional function space 위에서 입출력을 정의하기 위해 다음과 같은 기호들을 사용합니다.

- $D \subset \mathbb{R}^d$, $D' \subset \mathbb{R}^{d'}$ : input function과 output function이 정의되는 bounded open domain (많은 PDE 문제에서는 $D = D'$)
- $\mathcal{A} = \mathcal{A}(D; \mathbb{R}^{d_a})$ : input function $a : D \to \mathbb{R}^{d_a}$ 들이 속하는 infinite-dimensional Banach space
- $\mathcal{U} = \mathcal{U}(D'; \mathbb{R}^{d_u})$ : output function $u : D' \to \mathbb{R}^{d_u}$ 들이 속하는 infinite-dimensional Banach space
- $\mathcal{G}^\dagger : \mathcal{A} \to \mathcal{U}$ : 근사하고자 하는 target operator (일반적으로 non-linear map; PDE에서는 초기 조건이나 계수 함수 $a$를 solution $u$로 보내는 solution operator)
- $\mathcal{G}_\theta : \mathcal{A} \to \mathcal{U}$ : finite-dimensional parameter $\theta \in \Theta \subset \mathbb{R}^p$로 parameterized된 Neural Operator model
- $\mu$ : input function space $\mathcal{A}$ 위에 정의된 probability measure

위 notation들을 한 번에 직관적으로 정리해 보면 이렇습니다.
domain $D$ 위에서 정의된 여러 input function들($\mathcal{A}$) 중 하나인 $a$가 probability measure $\mu$로부터 주어지면, 실제 물리 법칙이나 PDE에 해당하는 $\mathcal{G}^\dagger$가 이를 domain $D'$ 위의 output function $u \in \mathcal{U}$로 변환해 줍니다.
우리가 만들 Neural Operator $\mathcal{G}_\theta$는 바로 이 실제 변환 $\mathcal{G}^\dagger$의 동작을 finite-dimensional parameter $\theta$만으로 흉내 내는 model이라고 볼 수 있습니다.

추가로, 여기서 등장하는 [Banach space](https://en.wikipedia.org/wiki/Banach_space)는 **complete normed vector space**를 의미합니다.
쉽게 말해 norm이 정의되어 있어 원소 사이의 거리나 크기를 잴 수 있고, 그 안에서 수렴하는 sequence의 극한이 공간 밖으로 빠져나가지 않는 vector space입니다(대표적인 예로 $L^p$ space가 있습니다).
우리가 익숙한 $\mathbb{R}^d$에서 norm으로 거리를 재고 optimization을 수행하듯, infinite-dimensional function space 위에서도 두 함수 사이의 오차와 수렴성을 안정적으로 다루기 위해 Banach space를 기본 setting으로 삼는다고 이해하시면 됩니다.



#### Problem Setting

이제 실제로 이 Neural Operator의 optimization 문제를 어떻게 정의하는지 살펴보도록 하겠습니다.
우리의 목표는 $N$개의 입출력 function pair 관측 data를 이용해 실제 operator $\mathcal{G}^\dagger$를 잘 근사하는 $\mathcal{G}_\theta$를 찾는 것입니다.

$$
\{(a_j, u_j)\}_{j=1}^{N}, \qquad a_j \sim \mu \;\text{(i.i.d.)}, \qquad u_j = \mathcal{G}^\dagger(a_j)
$$

이때 두 output function 사이의 오차를 측정하는 cost functional $C : \mathcal{U} \times \mathcal{U} \to \mathbb{R}$ (예: relative $L^2$ error)를 도입하면, 이상적인 최적화 문제는 probability measure $\mu$에 대한 expectation을 최소화하는 형태로 쓸 수 있습니다.

$$
\min_{\theta \in \Theta} \; \mathbb{E}_{a \sim \mu} \left[ C\big(\mathcal{G}_\theta(a), \, \mathcal{G}^\dagger(a)\big) \right]
$$

하지만 실제 상황에서는 $\mu$ 전체를 알 수 없고 finite한 $N$개의 sample $\{(a_j, u_j)\}_{j=1}^{N}$만 주어지므로, 기존 deep learning과 마찬가지로 Empirical Risk Minimization(ERM) 형태로 근사하여 학습합니다.

$$
\min_{\theta \in \Theta} \; \frac{1}{N} \sum_{j=1}^{N} C\big(\mathcal{G}_\theta(a_j), \, u_j\big)
$$

수식 형태만 보면 기존 supervised learning의 loss 최소화 문제와 굉장히 닮아 있습니다.
다만 결정적인 차이는 **입력 $a_j$와 출력 $u_j$가 고정된 크기의 vector가 아니라 infinite-dimensional function**이라는 점입니다.

#### Discretization

아쉽게도 여기서... 현실적인 문제가 하나 따라옵니다.
이론적으로는 $\mathcal{A}$와 $\mathcal{U}$가 infinite-dimensional function space이지만, 실제 컴퓨터 메모리에 continuous function 전체를 그대로 올릴 수는 없습니다.
따라서 실제로는 각 function이 domain 위의 finite한 grid(또는 mesh)에서 평가된 point evaluations 형태로 주어집니다.

- input function $a_j$의 관측: $D_j = \{x_1, \ldots, x_n\} \subset D$ 위에서의 값 $\{a_j(x_k)\}_{k=1}^{n}$
- output function $u_j$의 관측: $D^\prime_j = \{y_1, \ldots, y_m\} \subset D^\prime$ 위에서의 값 $\{u_j(y_k)\}_{k=1}^{m}$

중요한 점은 **이 discretization이 모든 sample에서 항상 같을 필요도 없고, training과 inference 시점의 resolution이 같을 필요도 없다**는 것입니다.
즉, Neural Operator는 수식상 function space $\mathcal{A} \to \mathcal{U}$ 위에서 정의되므로, 특정 grid 크기 $n$에 묶이지 않고 동일한 parameter $\theta$로 다양한 resolution의 입력을 일관되게 처리할 수 있어야 합니다(**`Discretization-Invariance`**).

예를 들어 domain을 $[0, 1]$ 구간으로 normalize해 두고 생각하면 이해가 더 쉽습니다.
resolution을 바꾼다는 것은 결국 똑같은 $[0, 1]$ 구간을 얼마나 촘촘한 비율로 쪼개느냐의 차이일 뿐입니다(가령 64등분하면 $1/64$ 간격, 256등분하면 $1/256$ 간격).
즉, 그 위에 놓인 continuous function 자체는 변하지 않으므로, grid를 어떤 비율로 쪼개어 관측하든 동일한 operator $\mathcal{G}_\theta$가 일관되게 동작해야 합니다.

## How to Implement Neural Operator?

그렇다면 이제 가장 현실적인 질문이 남습니다.
앞에서 $\mathcal{G}_\theta$를 infinite-dimensional function space 사이의 mapping이라고 정의는 했는데, 과연 이걸 우리가 실제로 쓰는 유한 차원 deep learning model로 어떻게 구현할 수 있을까요?
결국 컴퓨터 위에서 돌아가는 model은 finite-dimensional parameter $\theta$를 가지고, discretized된 grid 위의 값들을 입력으로 받아서 계산을 해야 합니다.
그러면서도 특정 resolution에 묶이지 않고, function space에서의 operator처럼 동작하도록 architecture를 잘 설계해야 하는 것입니다.

현재까지 이 문제를 푸는 대표적인 approach는 크게 두 가지 갈래로 나눌 수 있습니다.

1. **`Branch-Trunk 기반 approach`** (e.g., DeepONet): input function $a$의 정보를 추출할 수 있는 Network (Branch)와 출력 위치 좌표 $y$의 정보를 추출할 수 있는 Network (Trunk)를 따로 둔 뒤, 둘의 inner product로 output function 값을 근사하는 방식입니다. (Universal Approximation Theorem for Operators 기반)
2. **`Iterative Kernel Integral 기반 approach`** (e.g., FNO): 기존 MLP의 한 layer에서 하는 matrix multiplication($\sum_j W_{ij} v_j$)을 연속 공간의 integral operator($\int \kappa(x, y) v(y)\,dy$)로 치환해서 여러 layer를 쌓는 방식입니다. 앞서 formulation을 참고한 논문에서 말하는 일반적인 Neural Operator framework가 바로 이 흐름이고, 여기서 가장 대표적으로 쓰이는 model이 [FNO (Fourier Neural Operator)](https://arxiv.org/abs/2010.08895)입니다.

둘 다 결국 "어떻게 하면 finite한 parameter로 infinite-dimensional operator를 잘 근사할까?"라는 같은 고민에서 출발했지만, architecture를 풀어내는 방식이 꽤 다릅니다.
그럼 이제 두 갈래의 대표 model인 DeepONet과 FNO를 차례대로 살펴보도록 하겠습니다.

### Branch-Trunk Approach (Case: DeepONet)

> 먼저, Branch-Trunk approach를 그 대표 model 중 하나인 [DeepONet](https://arxiv.org/abs/1910.03193)을 기반으로 살펴보도록 하겠습니다.

앞에서 Neural Operator의 목표는 input function $a$를 넣었을 때 output function $u = \mathcal{G}(a)$를 얻는 것이라고 했습니다.
그런데 실제 우리가 궁금한 것은 결국 **출력 domain $D'$ 위의 특정 위치 $y$에서 그 함수가 어떤 값을 가지는가**, 즉 $\mathcal{G}(a)(y)$의 값입니다.
이를 예측하기 위해 model이 알아야 할 정보는 크게 두 가지로 나눌 수 있습니다.
하나는 *"지금 어떤 input function $a$가 주어졌는가?"* 이고, 다른 하나는 *"출력 공간의 어느 좌표 $y$에서 값을 알고 싶은가?"* 입니다.
그리고 이를 해결하기 위해 제시한 DeepONet의 핵심 방향은 성격이 전혀 다른 이 두 정보를 하나의 model에서 처리하는 것이 아닌, 각각의 역할을 전담하는 두 개의 sub-network(**`Branch Net`**, **`Trunk Net`**)로 따로 처리 후 합치자!라는 맥락입니다.

#### Preliminary: Universal Approximation Theorem for Operators

들어가기전에, 두개의 다른 성질의 neural network를 어떻게 합칠 수 있을까?라는 생각이 들 수 있습니다.
하지만 우리에겐... (사실상) 조상님들이 미리 수학적으로 이를 bound를 잡아서 수학적으로 무리없게 진행하게 해주는 방법을 제시해주셨는데 그게 **Universal Approximation Theorem for Operators**라는 개념입니다. 
이 개념 역시 DeepONet 논문에 잘 나와있는데 이를 간단하게 아래와 같이 정리할 수 있습니다.
*(원 논문에서는 input function을 $u$로 표기하지만, 앞선 notation과의 통일을 위해 여기서는 $a$로 표기하겠습니다.)*

> **Theorem (Universal Approximation Theorem for Operators, Chen & Chen, 1995):**
> Suppose that $\sigma$ is a continuous non-polynomial function, $X$ is a Banach space, $K_1 \subset X$ and $K_2 \subset \mathbb{R}^d$ are two compact sets in $X$ and $\mathbb{R}^d$, respectively, $V$ is a compact set in $C(K_1)$, and $\mathcal{G}$ is a nonlinear continuous operator mapping $V$ into $C(K_2)$. Then, for any $\epsilon > 0$, there exist positive integers $n, p, m$, constants $c_i^k, \xi_{ij}^k, \theta_i^k, \zeta_k \in \mathbb{R}$, $w_k \in \mathbb{R}^d$, and $x_j \in K_1$ ($i=1,\ldots,n$, $k=1,\ldots,p$, $j=1,\ldots,m$) such that
>
> $$
> \left\lvert \mathcal{G}(a)(y) - \sum_{k=1}^{p} \underbrace{\sum_{i=1}^{n} c_i^k \, \sigma\!\left(\sum_{j=1}^{m} \xi_{ij}^k a(x_j) + \theta_i^k\right)}_{\text{Branch}} \underbrace{\sigma\!\left(w_k \cdot y + \zeta_k\right)}_{\text{Trunk}} \right\rvert < \epsilon
> $$
>
> holds for all $a \in V$ and $y \in K_2$.

***Proof:***
*(엄밀한 증명은 [원 논문](https://ieeexplore.ieee.org/document/392253)을 확인해주시고, 여기서는 핵심 흐름만 간단히 살펴보겠습니다. 수식 증명이 부담스러우시면 바로 아래 직관 요약으로 넘어가셔도 무방합니다.)*

먼저 $V$가 compact하고 $\mathcal{G}$가 continuous하므로, 출력 함수 집합 $\mathcal{G}(V) \subset C(K_2)$ 역시 compact합니다.
따라서 *모든* $a \in V$에 대해 출력 함수 $\mathcal{G}(a)(y)$를 좌표 $y$에만 의존하는 공통의 finite한 basis $\sigma(w_k \cdot y + \zeta_k)$의 선형 결합으로 근사할 수 있으며, 이 항이 바로 Trunk Network에 해당합니다:

$$
\left\lvert \mathcal{G}(a)(y) - \sum_{k=1}^{p} c_k(a)\, \sigma(w_k \cdot y + \zeta_k) \right\rvert < \frac{\epsilon}{2}
$$

여기서 각 계수 $c_k(a)$는 input function $a \in V$를 실수로 보내는 continuous functional입니다.
이제 $V$의 compactness 덕분에 finite한 sensor 값 $[a(x_1), \ldots, a(x_m)] \in \mathbb{R}^m$만으로 함수 $a$를 충분히 대표할 수 있으므로, 기존 **Universal Approximation Theorem for Functions**을 적용해 각 $c_k(a)$를 1-layer MLP $\hat{c}_k(a)$로 근사할 수 있습니다.
바로 이 $\hat{c}_k(a)$가 input function의 정보를 뽑아 계수를 만드는 Branch Network의 역할을 합니다:

$$
\left\lvert c_k(a) - \hat{c}_k(a) \right\rvert < \delta, \qquad \text{where } \hat{c}_k(a) = \sum_{i=1}^{n} c_i^k \, \sigma\!\left(\sum_{j=1}^{m} \xi_{ij}^k a(x_j) + \theta_i^k\right)
$$

마지막으로 $K_2$가 compact하고 $\sigma$가 continuous하므로 Trunk Network 항은 $\lvert \sigma(w_k \cdot y + \zeta_k) \rvert \le M$으로 bound됩니다.
따라서 Branch Network의 근사 오차를 $\delta < \frac{\epsilon}{2 p M}$이 되도록 잡고 triangle inequality를 적용하면, 두 network의 inner product가 만드는 전체 오차는 다음과 같이 bound됩니다:

$$
\begin{aligned}
&\left\lvert \mathcal{G}(a)(y) - \sum_{k=1}^{p} \hat{c}_k(a)\, \sigma(w_k \cdot y + \zeta_k) \right\rvert \\
&\quad \le \left\lvert \mathcal{G}(a)(y) - \sum_{k=1}^{p} c_k(a)\, \sigma(w_k \cdot y + \zeta_k) \right\rvert \\
&\qquad + \sum_{k=1}^{p} \left\lvert c_k(a) - \hat{c}_k(a) \right\rvert \left\lvert \sigma(w_k \cdot y + \zeta_k) \right\rvert \\
&\quad < \frac{\epsilon}{2} + p M \delta < \epsilon \qquad \Box
\end{aligned}
$$

---

결국 이 Theorem의 핵심은 Branch와 Trunk의 inner product 형태로 **아무리 복잡한 non-linear continuous operator라도 원하는 정확도까지 근사할 수 있다**는 점입니다.
좀 더 직관적으로 보면, 선형대수에서 $p$개의 basis vector를 선형 결합해 임의의 vector를 표현하는 것과 같은 맥락입니다.
즉, Trunk Network가 출력 공간을 표현할 $p$개의 basis function을 만들어 주고, Branch Network가 주어진 input function $a$에 맞는 각 basis의 계수(coefficient)를 예측해, **이들의 선형 결합으로 continuous operator를 근사하는 구조**라고 이해하시면 됩니다.
원래 정리는 *1-layer(shallow) network* 기준의 존재성 결과이지만, DeepONet은 이 구조를 **deep neural network로 확장해 실제 문제에서도 학습이 잘 되도록 설계한 model**이라고 보시면 됩니다.

(사실, 엄밀히는 선형대수의 basis처럼 이 $p$개의 함수가 서로 orthogonal하거나 linearly independent하도록 강제되지는 않지만, 출력 공간을 표현하기 위해 학습된 learned basis functions로 해석합니다.)

#### DeepONet

이제 DeepONet이 실제로 어떻게 구현되는지 살펴보겠습니다.
앞부분을 Branch Net, 뒷부분을 Trunk Net으로 denote하면 아래와 같이 표현할 수 있습니다.

$$
\mathcal{G}_\theta(a)(y) = \sum_{k=1}^{p} b_k\big(a(x_1), \ldots, a(x_m)\big)\, t_k(y) + b_0
$$

*(여기서 bias term $b_0 \in \mathbb{R}$는 이론상 필수는 아니지만, 실제 학습에서 generalization 성능을 높여 주기 때문에 추가합니다; 초기 condition 설정 등에 영향을 줄 수 있습니다.)*

- **`Branch Net`**: input function $a$를 미리 고정된 $m$개의 sensor 위치 $\{x_1, \ldots, x_m\} \subset D$에서 평가한 vector $[a(x_1), \ldots, a(x_m)] \in \mathbb{R}^m$을 입력받아, $p$-차원 coefficient vector $\mathbf{b} = [b_1, \ldots, b_p]^\top \in \mathbb{R}^p$를 출력 (입력 data 형태에 따라 MLP뿐 아니라 CNN, ResNet 등 다양한 backbone 활용 가능)
- **`Trunk Net`**: 출력 domain 위의 임의의 query 좌표 $y \in D'$를 입력받아, $p$-차원 basis vector $\mathbf{t}(y) = [t_1(y), \ldots, t_p(y)]^\top \in \mathbb{R}^p$를 출력 (일반적으로 MLP 사용)
- **`Inner Product`**: 두 network가 출력한 $p$-차원 vector의 inner product에 bias $b_0$를 더해 최종 예측값 $\mathcal{G}_\theta(a)(y)$를 계산

![deeponet_arch]({{ '/images/26-12-25/paper_figures/deeponet_architecture.png' | relative_url }}){: width="90%" style="display: block; margin: 0 auto;"}

<center>
    <b>Figure 1. Stacked & Unstacked DeepONet Architecture (from <a href="https://arxiv.org/abs/1910.03193">DeepONet</a>)</b>
</center>
&nbsp;

여기서 DeepONet의 장점은 basis function 자체를 학습한다는 것입니다.
즉, Trunk Net이 학습 data로부터 **해당 PDE의 출력 공간 $\mathcal{U}$를 가장 잘 조립할 수 있는 $p$개의 basis function $t_1(y), \ldots, t_p(y)$ 자체를 직접 학습**합니다.
그리고 새로운 input function $a$가 들어오면, Branch Net이 *"이 입력에 대해서는 각 basis를 어떤 비율로 섞으면 되는지"*에 해당하는 계수 $b_1(a), \ldots, b_p(a)$만 예측해 선형 결합으로 해를 만들어 내는 것입니다.

다만, 한계도 꽤나 명확한데, Branch Net은 학습할 때 정해 둔 *고정된 $m$개의 sensor 위치* $\{x_1, \ldots, x_m\}$에서의 값만 입력으로 받아야 합니다. 
즉, 출력 쪽은 resolution에 자유롭지만 **입력 쪽의 grid** 가 fixed 돼있기 때문에 given data의 dimension에 영향을 많이 받게 됩니다.

### Kernel Integral Operator (Case: FNO)

> 다음으로, Kernel Integral Operator approach를 그 대표 model 중 하나인 [FNO (Fourier Neural Operator)](https://arxiv.org/abs/2010.08895)를 기반으로 살펴보도록 하겠습니다.

앞선 DeepONet에서는 출력 좌표 $y$에 대해서는 resolution에 자유로웠지만, 입력 쪽은 미리 정해 둔 sensor grid에 묶여 있다는 한계가 있었습니다.
기존 neural network가 grid 크기에 종속되는 가장 근본적인 이유는, 각 layer가 유한 차원 vector에 대한 matrix multiplication($\sum_j W_{ij} v_j$)으로 정의되어 있기 때문입니다.
여기서 착안한 핵심 아이디어는 이 합(sum)을 연속 공간의 적분(integral), 즉 $\int_D \kappa(x, y) v(y)\,dy$ 형태로 확장하는 것입니다. 
*(실제로 선형 PDE의 해가 Green's function을 이용한 적분 $u(x) = \int_D G(x, y) f(y)\,dy$ 꼴로 표현된다는 점을 떠올려 보면, 물리적으로도 아주 자연스러운 선택입니다.)*
즉, 입력과 출력을 따로 쪼개서 내적하는 DeepONet과 달리, neural network의 layer 자체를 function space 위에서 동작하는 **`Kernel Integral Operator`** 로 바꿔서 쌓자! 라는 맥락입니다.

그렇다면 이를 어떻게 처리하는지 살펴보도록 하겠습니다.

#### Preliminary: Iterative Kernel Integral Operator

먼저 FNO의 구체적인 구현으로 넘어가기 전에, [원 논문](https://www.jmlr.org/papers/volume24/21-1524/21-1524.pdf)에서 제시하는 Kernel Integral 기반 architecture의 전체 뼈대부터 살펴보겠습니다.
전체 구조는 의외로 우리가 잘 아는 deep neural network와 크게 다르지 않습니다.
생각해 보면, 기존 deep learning에서 integral이 아니라 summation (matrix multiplication)만 썼던 이유는 다루는 대상이 discrete한 finite-dimensional vector였기 때문입니다.
즉, 여러 layer를 쌓아 합성하는 큰 틀 자체는 별반 다르지 않고, 그 안에 들어가는 연산을 continuous function 관점에서 integral로 다시 표현했을 뿐입니다.
이를 전체 합성 구조로 나타내면 다음과 같습니다.

$$
\mathcal{G}_\theta := \mathcal{Q} \circ \left(\mathcal{L}_T \circ \cdots \circ \mathcal{L}_1 \right) \circ \mathcal{P}
$$

- **`Lifting`** ($\mathcal{P}$): input function $a(x) \in \mathbb{R}^{d_a}$를 각 위치 $x$마다 pointwise하게 더 높은 채널 차원의 latent representation $v_0(x) \in \mathbb{R}^{d_v}$로 올려 주는 local transformation (기존 deep learning의 input embedding / stem layer와 유사; 보통 얕은 MLP나 linear layer 사용)
- **`Iterative Kernel Integral Layers`** ($\mathcal{L}_1, \ldots, \mathcal{L}_T$): latent function $v_0 \mapsto v_1 \mapsto \cdots \mapsto v_T$를 순차적으로 업데이트하는 핵심 block (기존 deep learning에서 backbone의 block별 latent representation 업데이트와 유사)
- **`Projection`** ($\mathcal{Q}$): 마지막 layer를 통과한 $v_T(x) \in \mathbb{R}^{d_v}$를 다시 원래 원하는 출력 차원 $u(x) \in \mathbb{R}^{d_u}$로 pointwise하게 내려 주는 local transformation (기존 deep learning의 output head / final linear projection과 유사)

여기서 가장 중요한 부분은 당연히 Iterative Kernel Integral Layer ( $\mathcal{L}\_{t}$ ) 부분입니다.
기존 MLP에서 하나의 layer가 $v_{t+1} = \sigma(W v_t + b)$ 형태로 정의된다면, 여기서는 이를 function space로 그대로 확장해 다음과 같이 정의합니다.

$$
v_{t+1}(x) = \sigma\!\left( W v_t(x) + (\mathcal{K}_\phi v_t)(x) \right), \qquad \forall x \in D
$$

- **`Local path`** ($W v_t(x)$): 각 좌표 $x$에서 채널 간 정보만 섞어 주는 pointwise linear transformation (ResNet의 skip connection이나 $1 \times 1$ convolution과 비슷한 역할)
- **`Non-local path`** ($(\mathcal{K}_\phi v_t)(x)$): domain $D$ 전체에 걸쳐 다른 위치 $y$들의 정보를 모아 오는 Kernel Integral Operator

$$
(\mathcal{K}_\phi v_t)(x) := \int_D \kappa_\phi(x, y)\, v_t(y)\, dy
$$

수식을 잘 보면 결국 우리가 기존 neural network에서 쓰던 matrix multiplication의 합($\sum_j W_{ij} v_j$)을 연속 공간의 적분($\int_D \kappa_\phi(x, y) v_t(y)\,dy$)으로 일반화한 형태입니다.
여기서 핵심은 **kernel $\kappa_\phi(x, y)$ 자체가 고정된 grid index가 아니라 연속 좌표 $(x, y)$의 함수로 정의된다**는 점입니다.
덕분에 입력이 어떤 resolution의 grid 위에서 주어지든 그 grid 위에서 수치 적분(quadrature)으로 근사해 계산할 수 있고, 결과적으로 discretization-invariance를 **입력과 출력 모두에서 구조적으로 확보**할 수 있게 됩니다.

다만, 여기에도 현실적인 병목이 존재합니다.
이론과 별개로, domain $D$ 위에 $N$개의 grid point가 있을 때 모든 $(x, y)$ 쌍에 대해 $\kappa_\phi(x, y)$를 직접 평가해서 적분을 계산하면 **한 layer당 $O(N^2)$의 계산 비용**이 듭니다. (LLM의 self-attention 연산과 유사)
특히나 당시에는 지금처럼 LLM 최적화 기법들이 많이 발전되지 않았고, GPU도 A100 정도가 최고였던 때라 연산 최적화가 필수적이었습니다.
이때 방법론적인 관점에서 이런 $O(N^2)$ 적분 연산을 최적화시키기 위해 나온 방법 중 하나가 **`FNO (Fourier Neural Operator)`** 입니다.

#### FNO (Fourier Neural Operator)

단도직입적으로 설명 들어갑니다!

FNO는 앞서 본 $O(N^2)$ Kernel Integral Operator의 계산 병목을 **주파수 도메인(Fourier space)** 으로 옮겨서 해결한 architecture입니다.
전체 아이디어는 크게 3가지로 나눌 수 있는데, 바로 **Convolutional Parameterization**, **Fourier Transform (FFT)**, 그리고 **Truncation**입니다.
그럼 하나씩 세부적으로 살펴보도록 하겠습니다.

**1. Translation-Invariant Kernel → Convolution**

먼저 일반 kernel $\kappa_\phi(x, y)$가 두 좌표의 절대 위치가 아니라 상대적인 거리 차이 $(x - y)$에만 의존한다고 가정합니다($\kappa_\phi(x, y) = \kappa_\phi(x - y)$).
그러면 앞선 integral operator는 정확히 다음과 같이 **Convolution** 형태로 바꿀 수 있습니다:

$$
(\mathcal{K}_\phi v_t)(x) = \int_D \kappa_\phi(x - y)\, v_t(y)\, dy = (\kappa_\phi * v_t)(x)
$$

**2. Convolution Theorem + FFT ($O(N^2) \to O(N \log N)$)**

이제, Convolution 형태로 처리할 수 있다면 **Convolution Theorem**에 의해 domain을 바꿔서 연산 최적화를 시킬 수 있습니다.
즉, Theorem에 의해 **공간 domain에서의 convolution은 Fourier/Frequency domain에서는 단순 곱셈(pointwise multiplication)** 이 됩니다:

$$
\mathcal{F}(\mathcal{K}_\phi v_t) = \mathcal{F}(\kappa_\phi) \cdot \mathcal{F}(v_t)
$$

이때 공간 domain에서 $\kappa_\phi$를 학습한 뒤 매번 Fourier transform을 거치는 대신, **Frequency domain의 $\mathcal{F}(\kappa_\phi)$ 자체를 learnable complex weight $R_\phi$로 직접 parameterize**할 수 있습니다.
그리고 이렇게 곱셈 연산을 마친 결과에 inverse Fourier transform($\mathcal{F}^{-1}$)을 취해 다시 원래의 공간 domain으로 되돌려 놓으면 다음과 같이 정리됩니다:

$$
(\mathcal{K}_\phi v_t)(x) = \mathcal{F}^{-1}\!\Big( R_\phi \cdot (\mathcal{F} v_t) \Big)(x)
$$

여기에 **FFT (Fast Fourier Transform)**를 적용하면, 원래 $O(N^2)$이 걸리던 적분 연산을 **$O(N \log N)$** 으로 줄여서 처리할 수 있게 됩니다.

**3. Mode Truncation ($k_{\max}$) → Discretization-Invariance**

마지막으로 FNO에서는 FFT로 얻은 전체 frequency 성분 중 **저주파 핵심 모드 $k_{\max}$개만 남기고 나머지 고주파 모드는 잘라낸 뒤** $R_\phi$를 곱합니다(**`Mode Truncation`**).
*(실제로 실험을 진행해보면, 물리 현상이나 PDE 해의 큰 구조는 주로 저주파 성분에 담겨 있고, 고주파는 noise이거나 parameter 낭비로 이어지는 경우가 많기 때문입니다.)*

이렇게 앞선 3단계를 모두 합치면, FNO의 **`Fourier Layer`** 는 최종적으로 아래와 같이 정리됩니다:

$$
v_{t+1}(x) = \sigma\!\left( W v_t(x) + \mathcal{F}^{-1}\!\Big( R_\phi \cdot (\mathcal{F} v_t) \Big)(x) \right)
$$

- **`Spectral path`** ($\mathcal{F}^{-1}(R_\phi \cdot \mathcal{F} v_t)$): 저주파 $k_{\max}$개 모드에서 domain 전체의 global interaction을 $O(N \log N)$으로 처리
- **`Local path`** ($W v_t(x)$): mode truncation 과정에서 빠질 수 있는 고주파 성분이나 non-periodic boundary 정보를 보완 *(여기에 non-linear activation $\sigma$가 함께 들어가면서 layer를 거칠수록 고주파 디테일도 자연스럽게 복원)*

![fno_arch]({{ '/images/26-12-25/paper_figures/fno_architecture.png' | relative_url }}){: width="92%" style="display: block; margin: 0 auto;"}

<center>
    <b>Figure 2. Full Architecture of Fourier Neural Operator & Fourier Layer (from <a href="https://arxiv.org/abs/2010.08895">FNO</a>)</b>
</center>
&nbsp;

여기서 FNO가 **`Zero-shot Super-resolution`** 까지 가능한 이유를 바로 알 수 있습니다.
학습되는 parameter $R_\phi$의 크기가 입력 grid 개수 $N$이 아니라 **고정된 주파수 모드 수 $k_{\max}$와 채널 수 $d_v$에만 의존**하기 때문입니다.
예를들어, $64 \times 64$ 같은 저해상도 grid에서 학습한 $R_\phi$를 그대로 $256 \times 256$ 고해상도 입력에 넣어도 parameter shape이 충돌하지 않고 바로 inference가 가능합니다.
또한 작은 local kernel을 여러 층 쌓아야 하는 기존 CNN과 달리, 한 layer만으로 domain 전체의 정보를 주고받는 **Global Receptive Field**를 가질 수 있다는 것도 큰 장점입니다.

다만, FNO 역시 한계가 존재합니다.
기본적으로 FFT이기 때문에 **uniform(regular) grid와 periodic boundary 조건** 에서 가장 잘 동작합니다.
*반면 비행기 날개나 자동차 외형처럼 복잡한 비정형 형상(irregular mesh) 위에서 정의된 문제에는 vanilla FNO를 그대로 적용하기 어렵다는 제약이 있습니다.*

## Experiments & Applications

지금까지 설명한 것들에 대해서 간단한 실험들을 통해 살펴보도록 하겠습니다.
사실 최근 블로그들 보면 비슷~한 실험 예시만 보여줘서 조금 재미가 없는데...
그래도 대표적인 예시를 아예 안 넣을 수는 없으니, Gemini와 직접 짜본 Hands-on Experiments에 더해 최근 대규모 데이터셋을 다룬 논문 속 figure들까지 같이 살펴보도록 하겠습니다!

### Hands-on Experiments

#### DeepONet: 2D Annular Domain & Learned Basis

먼저 DeepONet을 테스트해 볼 문제는 가운데가 뚫려 있는 **2D Annulus(링 형상, $r \in [0.4, 1.0]$)** 위에서의 steady-state heat conduction (Laplace PDE, $\nabla^2 u = 0$)입니다.
혈관 단면이나 파이프 벽면처럼 직사각형 grid로 딱 떨어지지 않는 *irregular geometry* 이다 보니, DeepONet처럼 임의의 좌표를 바로 query하는 방식이 어떻게 동작하는지 보기에 꽤 괜찮은 예시입니다.

실험 setting은 아래와 같습니다.

- **Input function** ($a(\theta)$): 내벽($r = 0.4$) 위에 주어지는 임의의 경계 온도 분포 (외벽 $r = 1.0$은 $u = 0$으로 고정)
- **Branch Net 입력**: 내벽에 고정된 $m = 48$개 sensor 위치에서의 관측값 $[a(\theta_1), \ldots, a(\theta_{48})]$
- **Trunk Net 입력**: 링 내부의 임의의 연속 좌표 $(x, y)$
- **Train vs. Test**: 학습할 때는 함수당 **120개의 무작위 scattered points**만 사용하고, 테스트할 때는 **10,800개의 조밀한 연속 mesh** 전체에 대해 예측 수행 *(실험 코드는 <a href="{{ '/images/26-12-25/DeepONet.ipynb' | relative_url }}" download>DeepONet.ipynb</a>에서 바로 다운받으실 수 있습니다.)*

![deeponet_annulus]({{ '/images/26-12-25/deeponet_annulus_prediction.png' | relative_url }}){: width="95%" style="display: block; margin: 0 auto;"}

<center>
    <b>Figure 3. DeepONet on 2D Annular Domain (Sparse Train → Dense Test)</b>
</center>
&nbsp;

Figure 3을 보면, 학습할 때는 왼쪽 그림처럼 도메인 위에 듬성듬성 찍힌 120개의 점만 봤는데도 **테스트에서는 10,800개의 조밀한 점 전체를 3.31%의 relative $L^2$ error로 꽤 정확하게 예측**하는 걸 볼 수 있습니다.
Trunk Net이 grid index가 아니라 연속 좌표 $(x, y)$를 직접 입력받다 보니, *비정형 도메인에서도 출력 resolution에 묶이지 않고 원하는 위치를 자유롭게 query할 수 있다*는 점이 여기서 바로 보입니다.

여기에 더해, 앞에서 얘기했던 **"Trunk Net이 출력 공간 $\mathcal{U}$의 basis function $t_k(y)$ 자체를 학습한다"**는 부분도 실제로 확인해 볼 수 있습니다.
테스트 셋에서 Branch Net 계수 $\lvert b_k(a) \rvert$의 기여도가 큰 상위 6개 learned basis function $t_k(x, y)$를 링 도메인 위에 그대로 그려 보면 Figure 4와 같습니다.

![deeponet_trunk_basis]({{ '/images/26-12-25/deeponet_trunk_basis.png' | relative_url }}){: width="88%" style="display: block; margin: 0 auto;"}

<center>
    <b>Figure 4. Top-6 Learned Trunk Net Basis Functions on the 2D Annular Domain</b>
</center>
&nbsp;

별도로 polynomial 같은 수학적 basis를 정해 준 것도 아닌데, **Trunk Net이 data만 보고 링 도메인 위의 공간 패턴(learned basis functions)을 알아서 찾아낸 셈**입니다.
새로운 경계 조건 $a$가 들어오면, Branch Net은 이렇게 학습된 basis들을 어떤 비율로 섞을지 계수 $b_k(a)$만 뽑아서 선형 결합으로 최종 해를 만들어 냅니다.
즉, data 기반의 학습보다 function space를 학습한 것을 proxy하게 확인할 수 있습니다.

#### FNO: 2D Navier-Stokes & Zero-Shot Super-Resolution

다음은 FNO 차례입니다.
앞의 Opening과 Caveat에서 잠깐 꺼냈던 **2D Navier-Stokes (vorticity form)** 문제를 $[0, 1]^2$ periodic grid 위에서 직접 시뮬레이션해서 data를 만들고, FNO가 실제로 resolution 변화에 얼마나 잘 버티는지 확인해 봤습니다.

실험 setting은 아래와 같습니다.

- **Task**: 초기 vorticity 분포 $w_0(x)$를 입력받아 시간 $T$ 뒤의 유체 흐름 $w(x, T)$를 예측
- **Train Resolution**: 오직 **$32 \times 32$ 저해상도 grid**에서만 학습 진행 (FNO와 일반 2D CNN baseline을 동일한 조건에서 학습)
- **Test Resolution**: 재학습 없이 그대로 **$32 \times 32$**, **$64 \times 64$ (2×)**, **$128 \times 128$ (4×)** 해상도에서 zero-shot 평가 *(실험 코드는 <a href="{{ '/images/26-12-25/FNO.ipynb' | relative_url }}" download>FNO.ipynb</a>에서 바로 다운받으실 수 있습니다.)*

![fno_navier_stokes]({{ '/images/26-12-25/fno_navier_stokes_superres.png' | relative_url }}){: width="95%" style="display: block; margin: 0 auto;"}

<center>
    <b>Figure 5. FNO on 2D Navier-Stokes Vorticity (32×32 Train → 128×128 Zero-Shot Super-Resolution)</b>
</center>
&nbsp;

Figure 5를 보면, 윗줄($32 \times 32$, relative $L^2$ error 9.96%)로만 학습한 FNO에 아랫줄처럼 4배 촘촘한 **$128 \times 128$ 입력을 그대로 넣어도 별도의 fine-tuning 없이 거의 동일한 수준(10.25%)으로 유체의 소용돌이 패턴을 잡아내는 걸** 볼 수 있습니다.
앞에서 봤듯 Frequency domain의 parameter $R_\phi$가 grid 크기 $N$이 아니라 고정된 모드 수 $k_{\max}$에만 묶여 있기 때문에, *해상도가 달라져도 동일한 parameter로 바로 inference가 돌아가는 것*입니다.

그렇다면 기존 deep learning 방식(일반 2D CNN)과 비교했을 때는 어떨까요?
같은 $32 \times 32$ data로 학습한 2D CNN baseline과 해상도별 오차를 나란히 비교해 본 결과가 Figure 6입니다.

![fno_vs_cnn]({{ '/images/26-12-25/fno_vs_cnn_resolution.png' | relative_url }}){: width="95%" style="display: block; margin: 0 auto;"}

<center>
    <b>Figure 6. FNO vs. Standard 2D CNN Under Resolution Shift (32×32 → 64×64 → 128×128)</b>
</center>
&nbsp;

결과 차이가 꽤 뚜렷합니다.
**FNO는 해상도가 $32 \times 32 \to 64 \times 64 \to 128 \times 128$로 올라가도 relative $L^2$ error가 9.96% → 10.12% → 10.25%로 거의 일정하게 유지되는 반면, 일반 2D CNN은 32.65% → 48.07% → 58.27%로 오차가 크게 튀어 버립니다.**
이유는 생각보다 단순합니다.
일반 CNN의 $3 \times 3$ local kernel은 pixel 칸 수 기준으로 고정돼 있어서, 같은 $[0, 1]^2$ 공간을 4배 더 촘촘하게 쪼개면 물리적으로 바라보는 영역(receptive field)이 확 좁아져 버리기 때문입니다.
*결국 앞의 Caveat에서 짚었던 "고정된 grid 위의 vector로만 학습할 때 생기는 일반화 한계"를 FNO가 어떻게 풀어내는지 한눈에 확인할 수 있는 결과입니다.*

### Real-World Applications

앞의 Hands-on Experiments가 로컬 환경에서 직접 돌려볼 수 있는 축소판이었다면, 이제는 실제 대규모 과학·공학 문제에서 Neural Operator가 어떻게 쓰이고 있는지 주요 논문 figure들을 통해 살펴보겠습니다.
여기서 재미있는 부분은 **앞에서 정리한 두 architecture의 구조적 차이가 실제 응용 domain에서도 그대로 드러난다**는 점입니다.

#### FNO 계열: Regular Grid + Global Interaction

**1. 전 지구 기상 예보: [FourCastNet](https://arxiv.org/abs/2202.11214)**

우선 지구 전체의 대기 흐름을 생각해 보면, 위도·경도 $0.25^\circ$ regular grid 위에서 전 지구적인 global interaction이 일어나는 거대한 fluid dynamics 문제입니다.
NVIDIA에서 제안한 **FourCastNet**은 FNO를 Transformer 구조와 결합한 **AFNO (Adaptive Fourier Neural Operator)**를 적용해, 기존 슈퍼컴퓨터 기반 numerical solver(ECMWF IFS)로 수 시간 걸리던 **일주일치 전 지구 기상 예측을 2초 미만**으로 줄였습니다(수만 배 가속).
아래 Figure 7을 통해 그 결과를 확인할 수 있습니다.

![fourcastnet_mangkhut]({{ '/images/26-12-25/paper_figures/fourcastnet_typhoon_mangkhut.png' | relative_url }}){: width="95%" style="display: block; margin: 0 auto;"}

<center>
    <b>Figure 7. FourCastNet 96-hour Global Wind Speed Forecast: Typhoon Mangkhut & Hurricanes Florence, Isaac, Helene (from <a href="https://arxiv.org/abs/2202.11214">FourCastNet</a>)</b>
</center>
&nbsp;

Figure 7을 자세히 보면, 96시간 뒤의 전 지구 풍속 분포뿐만 아니라 좌우 확대 그림(Inset 1, 2)에서 태풍 망쿳(Mangkhut)과 허리케인 Florence, Isaac, Helene의 위치와 강도까지 실제 관측(Truth)과 상당히 유사하게 잡아내는 것을 확인할 수 있습니다.
즉, **예측 한 번에 2초도 안 걸리기 때문에 기존 numerical model로는 비용상 불가능했던 수천 개 규모의 ensemble forecasting이 가능해졌다**는 점이 이 연구의 핵심입니다.

**2. 지하 $\text{CO}_2$ 탄소 저장 시뮬레이션: [U-FNO](https://arxiv.org/abs/2109.03697)**

이를 뒷받침하는 또 다른 공학 사례가 아래 Figure 8의 **U-FNO**입니다.
탄소 포집·저장(CCS)에서는 지하 다공성 암반에 주입된 $\text{CO}_2$가 30년에 걸쳐 어떻게 퍼지고 압력이 쌓이는지(multiphase flow)를 예측해야 하는데, U-FNO는 FNO의 Fourier Layer에 U-Net path를 결합해 기존 numerical simulator 대비 수만 배 빠른 속도로 이를 풀어냈습니다.

![ufno_co2]({{ '/images/26-12-25/paper_figures/ufno_co2_vs_cnn.jpg' | relative_url }}){: width="95%" style="display: block; margin: 0 auto;"}

<center>
    <b>Figure 8. 30-Year Underground CO2 Gas Saturation Prediction: U-FNO vs. CNN (from <a href="https://arxiv.org/abs/2109.03697">U-FNO</a>)</b>
</center>
&nbsp;

Figure 8을 보면 바로 위 Hands-on Experiment에서 확인했던 패턴이 실제 공학 문제에서도 비슷하게 나타납니다.
30년 뒤 $\text{CO}_2$ gas saturation을 예측할 때 일반 CNN은 경계 주변에서 오차가 꽤 크게 남는 반면, **U-FNO는 $R^2 = 0.9988$ 수준으로 장기 multiphase flow를 훨씬 안정적으로 따라가는 것**을 볼 수 있습니다.

#### DeepONet 계열: Irregular Geometry & Multi-Physics

**1. 인체 대동맥 박리(Aortic Dissection) 손상 시뮬레이션: [Aortic Dissection DeepONet](https://arxiv.org/abs/2108.11985)**

반면, 인체 혈관 벽처럼 복잡한 3D 미세 조직과 irregular geometry에서는 regular grid 기반 FFT를 그대로 얹기가 쉽지 않습니다.
[원 논문](https://arxiv.org/abs/2108.11985)에서는 혈관 벽 층이 찢어지는 대동맥 박리 문제에서, 환자별 혈관 벽의 microstructure 분포를 입력받아 혈압이 올라갈 때 damage와 displacement가 어떻게 진행되는지를 DeepONet으로 모델링했습니다.

![deeponet_aortic]({{ '/images/26-12-25/paper_figures/deeponet_aortic_dissection_setup.png' | relative_url }}){: width="95%" style="display: block; margin: 0 auto;"}

<center>
    <b>Figure 9. Progressive Intramural Damage & Displacement in Aortic Dissection Modeled by DeepONet (from <a href="https://arxiv.org/abs/2108.11985">Aortic Dissection DeepONet</a>)</b>
</center>
&nbsp;

Figure 9처럼 실제 생체 조직은 geometry가 복잡하고 비정형적인데, 앞에서 2D 링(Annulus)으로 테스트해 본 것과 마찬가지로 **임의의 좌표를 바로 query할 수 있는 Trunk Net 구조** 덕분에 무거운 FEM simulation을 훨씬 빠르게 근사할 수 있습니다.

**2. Hypersonic 비행체 Shockwave + 화학 반응: [DeepM&Mnet](https://arxiv.org/abs/2011.03349)**

마지막으로, 단일 PDE를 넘어 *여러 물리 현상이 동시에 얽혀 있는 multi-physics 문제*로 확장한 사례도 아래 Figure 10을 통해 볼 수 있습니다.
hypersonic 비행체 주변의 shockwave 뒤에서는 초고온으로 공기가 해리되면서 fluid dynamics(속도 $U$, 온도 $T$)와 chemical reaction(species density $\rho_N, \rho_O, \rho_{NO}, \rho_{N_2}, \rho_{O_2}$)이 강하게 맞물려 돌아갑니다.

![deeponet_hypersonics]({{ '/images/26-12-25/paper_figures/deeponet_hypersonics_schematic.png' | relative_url }}){: width="92%" style="display: block; margin: 0 auto;"}

<center>
    <b>Figure 10. DeepM&Mnet: Combining Pre-trained DeepONet Building Blocks for Coupled Hypersonic Flow & Chemistry (from <a href="https://arxiv.org/abs/2011.03349">DeepM&Mnet</a>)</b>
</center>
&nbsp;

Figure 10을 보시면 각 physical field를 담당하는 **pre-trained DeepONet 여러 개를 레고 블록처럼 연결(plug-and-play)**해 둔 것을 알 수 있습니다.
즉, 이런 식으로 operator들을 조합하면 sparse sensor measurement만 가지고도 기존 CFD 대비 훨씬 빠르게 전체 flow field와 chemical species 분포를 동시에 복원해 낼 수 있습니다.

위 사례들을 종합해 봤을 때, *거대한 regular grid 위에서 global interaction을 빠르게 풀어야 하는 문제에는 FNO 계열이, 복잡한 irregular geometry나 sparse sensor 기반의 multi-physics 문제에는 DeepONet 계열이* 적절하다는 것을 확인할 수 있을 것 같습니다.

## Conclusion

### Wrap-Up (Gemini Neon으로 정리!!)

이번 포스팅에서는 기존 deep learning의 **`vector-to-vector`** 관점을 넘어, infinite-dimensional function space 사이의 변환(**`function-to-function`**)을 직접 학습하는 **`Neural Operator`** 의 개념과 대표적인 두 갈래(DeepONet, FNO)를 살펴봤습니다.

| 구분 | DeepONet (Branch-Trunk) | FNO (Kernel Integral) |
|---|---|---|
| **핵심 아이디어** | Branch(계수)와 Trunk(learned basis)의 inner product | Kernel integral을 Fourier domain의 multiplication으로 치환 (FFT) |
| **입력 grid 유연성** | 고정된 sensor 위치에 의존 | Resolution-invariant (Zero-shot super-resolution 가능) |
| **출력 좌표 유연성** | 임의의 연속 좌표 $y$ 자유롭게 query 가능 (grid-free) | Resolution-invariant (단, regular grid 전제) |
| **잘 맞는 문제** | irregular mesh, sparse sensor, multi-physics | 거대한 regular grid, global interaction이 큰 fluid/weather 문제 |

결국 Neural Operator의 핵심은 단순히 *"PDE를 빠르게 푸는 model이 하나 더 나왔다"* 라기보단, 기존 finite-dimensional vector 기반 model에 data를 무작정 많이 넣는 것만으로는 한계를 분명히 정의하고, **문제가 원래 놓여 있는 function space 구조에 맞게 재해석** 한 것이 main novelty인 것 같습니다 :-)

### 마치며...

최근에 Neural Operator를 공부하면서, 결국 AI 딸깍이 아니라 **problem formulation을 정확하게 하고 그에 맞는 방향으로 AI를 활용**하는 능력이 훨씬 중요하다는 것을 체감하는 요즘입니다.
다시말해, 앞으로 AI 모델 자체의 성능은 계속 올라가겠지만, 현존하는 real-problem을 푸는 것은 결국 data가 그 자체보단 *도메인 내에서의 문제를 다시 정의하는 것*부터 시작해서 다음 step을 밟아 나가는게 능력을 갖추는 것이 경쟁력이 될 것 같습니다.


저도 이제 막 공부를 하고 알아가는 단계라 생각보다 설명이 좀 부실할 수도 있고 틀린 부분이 있을 수도 있습니다.

혹시라도 제가 설명한 개념이나 수식 중에 틀린 부분이 있다면 언제든 지적해 주시고 고견 남겨 주시면 십분 반영하도록 하겠습니다!!😀😀

*긴 글 읽어주셔서 감사합니다!!*

---


<br>


## Reference

- Kovachki, Nikola, et al. "Neural Operator: Learning Maps Between Function Spaces With Applications to PDEs." JMLR'23 [[링크]](https://www.jmlr.org/papers/volume24/21-1524/21-1524.pdf)
- Chen, Tianping, and Hong Chen. "Universal approximation to nonlinear operators by neural networks with arbitrary activation functions and its application to dynamical systems." IEEE Transactions on Neural Networks (1995) [[링크]](https://ieeexplore.ieee.org/document/392253)
- Lu, Lu, et al. "Learning nonlinear operators via DeepONet based on the universal approximation theorem of operators." Nature Machine Intelligence (2021) [[링크]](https://arxiv.org/abs/1910.03193)
- Li, Zongyi, et al. "Fourier Neural Operator for Parametric Partial Differential Equations." ICLR'21 [[링크]](https://arxiv.org/abs/2010.08895)
- Pathak, Jaideep, et al. "FourCastNet: A Global Data-driven High-resolution Weather Model using Adaptive Fourier Neural Operators." arXiv'22 [[링크]](https://arxiv.org/abs/2202.11214)
- Wen, Gege, et al. "U-FNO: An enhanced Fourier neural operator-based deep-learning model for multiphase flow." Advances in Water Resources (2022) [[링크]](https://arxiv.org/abs/2109.03697)
- Yin, Minglang, et al. "Simulating progressive intramural damage leading to aortic dissection using DeepONet: an operator-regression neural network." Journal of the Royal Society Interface (2022) [[링크]](https://arxiv.org/abs/2108.11985)
- Mao, Zhiping, et al. "DeepM&Mnet for hypersonics: Predicting the coupled flow and finite-rate chemistry behind a normal shock using neural-network approximation of operators." Physics of Fluids (2021) [[링크]](https://arxiv.org/abs/2011.03349)
