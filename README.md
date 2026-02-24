# Learning Probability Density Functions using GAN

## Student Details
- **Name:** Ravish Sharma
- **Roll Number:** 102303651
- **Group:** 3C45

## Project Objective
The objective of this assignment is to learn an unknown probability density function (PDF) of a transformed random variable using a Generative Adversarial Network (GAN). The model is trained to generate samples that mimic the distribution of the transformed data without assuming any parametric form (like Gaussian or Exponential).

## Dataset
- **Source:** [India Air Quality Data](https://www.kaggle.com/datasets/shrutibhargava94/india-air-quality-data)
- **Feature Used:** $\text{NO}_2$ concentration.
- **File:** `data.csv`

## Methodology

### 1. Data Transformation
The input feature $x$ ($\text{NO}_2$) is transformed into a new variable $z$ using a specific function based on the student's roll number ($r = 102303651$):

$$ z = T_r(x) = x + a_r \cdot \sin(b_r \cdot x) $$

Where parameters $a_r$ and $b_r$ are calculated as:
- $a_r = 0.5 \cdot (r \mod 7)$
- $b_r = 0.3 \cdot ((r \mod 5) + 1)$

### 2. GAN Architecture
A Generative Adversarial Network is designed with two main components:
- **Generator ($G$):** Takes random noise as input and attempts to generate samples ($z_{fake}$) that resemble the real transformed data ($z$).
- **Discriminator ($D$):** Tries to distinguish between real samples ($z$) and fake samples ($z_{fake}$).

The network is trained until the generator can produce samples that are indistinguishable from the real data distribution.

### 3. density Estimation
After training, the generator is used to produce a large number of samples. The probability density function of these generated samples is estimated using Kernel Density Estimation (KDE) and histograms, and compared with the original data distribution.

## Files Included
- `assignment03`: Complete solution implemented using **TensorFlow/Keras**.
- `data.csv`: The dataset used for training.

## How to Run
1. Ensure you have the required libraries installed:
   ```bash
   pip install numpy pandas matplotlib seaborn torch tensorflow
   ```
2. Open  `assignment_solution_tf.ipynb` (for TensorFlow) in Jupyter Notebook or VS Code.
3. Run all cells to process the data, train the GAN, and visualize the results.

## Observations
The notebooks include visualizations for:
- The distribution of the transformed variable $z$.
- Training loss curves for both Generator and Discriminator.
- A comparison overlay of the Real PDF vs. the Generated PDF.
