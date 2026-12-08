# Sentiment and Emotion Analysis Using AI

An NLP and machine-learning project that predicts the **sentiment** and
**emotion** expressed in a text input. The project uses two CSV datasets
and two Logistic Regression-based classification pipelines. The trained
model files are saved as `.pkl` (Pickle) files so they can be loaded
later for prediction without training the models every time.

## 1. Project overview

This project performs two related but separate text-classification
tasks:

  -----------------------------------------------------------------------
  Task              Dataset           Text              Classifier
                                      representation    
  ----------------- ----------------- ----------------- -----------------
  Sentiment         Sentiment CSV     TF-IDF            Logistic
  analysis          dataset                             Regression

  Emotion analysis  Emotion CSV       TF-IDF (if used   Logistic
                    dataset           in the emotion    Regression
                                      pipeline)         
  -----------------------------------------------------------------------

-   **Sentiment analysis** identifies the sentiment category represented
    by a text, such as positive, negative, or neutral, depending on the
    labels available in the sentiment dataset.
-   **Emotion analysis** predicts the emotion category represented by a
    text, such as joy, sadness, anger, fear, love, or surprise,
    depending on the labels available in the emotion dataset.

The actual output labels are determined by the classes present in your
CSV files and the classes used during training.

## 2. Datasets

The project uses two separate CSV files. Keeping the datasets separate
allows each model to learn the label categories and language patterns
for its own task.

### A. Emotion dataset (`emotion.csv`)

This dataset is used to train the emotion-classification model.

It should contain: - A **text column** containing sentences, comments,
or other text samples. - An **emotion/label column** containing the
emotion category associated with each text sample.

Example structure (illustrative only):

  text                     emotion
  ------------------------ ---------
  I am so happy today!     joy
  I feel very upset.       sadness
  This makes me furious.   anger

### B. Sentiment dataset (`sentiment.csv`)

This dataset is used to train the sentiment-classification model.

It should contain: - A **text column** containing the text to analyse. -
A **sentiment/label column** containing the sentiment class.

Example structure (illustrative only):

  text                                sentiment
  ----------------------------------- -----------
  I really enjoyed this experience.   positive
  This was a terrible experience.     negative
  The product arrived today.          neutral

> **Important:** The table examples are illustrative. Use the real
> column names and labels from your own CSV files. Before training,
> check for missing values, duplicate records, inconsistent labels, and
> non-text entries.

## 3. Model implementation

The project follows a standard Natural Language Processing (NLP)
workflow.

### Step 1 --- Data loading and preparation

-   Load the emotion and sentiment CSV datasets separately using pandas.
-   Select the text feature and its corresponding target-label column
    for each task.
-   Handle missing or invalid records and prepare the text for
    vectorization.
-   Split each dataset into training and testing sets so model
    performance can be evaluated on unseen examples.

The exact cleaning operations and split ratio should match the training
code used in this project.

### Step 2 --- TF-IDF text vectorization

Machine-learning classifiers require numerical input. TF-IDF (Term
Frequency--Inverse Document Frequency) converts text into numerical
feature vectors.

TF-IDF gives greater importance to terms that are informative within a
document while reducing the influence of terms that occur very
frequently across many documents.

The vectorizer is fitted on the training text and then used to transform
the test text and future input text. The same fitted vectorizer must be
reused at prediction time; it must not be fitted again on individual
user inputs.

### Step 3 --- Logistic Regression classification

Logistic Regression is used as the classification algorithm.

-   **Sentiment model:** learns to map TF-IDF features to sentiment
    labels.
-   **Emotion model:** learns to map the text features to emotion
    labels.

The two tasks are trained independently because their target labels are
different. The models predict from the categories represented in their
respective training datasets.

### Step 4 --- Model evaluation

Evaluate each model using the held-out test data. Useful classification
metrics include:

-   Accuracy
-   Precision
-   Recall
-   F1-score
-   Confusion matrix

Add your actual evaluation results to the table below after running your
training code. Do not report example or assumed values as measured
results.

  -----------------------------------------------------------------------
  Model             Accuracy      Precision         Recall       F1-score
  ----------- -------------- -------------- -------------- --------------
  Sentiment     Add measured   Add measured   Add measured   Add measured
  model                value          value          value          value

  Emotion       Add measured   Add measured   Add measured   Add measured
  model                value          value          value          value
  -----------------------------------------------------------------------

## 4. Saved model files (`.pkl`)

After training, the required trained objects are serialized using Python
Pickle and stored together in one folder.

Depending on how the training code is implemented, the folder may
contain: - The fitted TF-IDF vectorizer for sentiment. - The trained
sentiment Logistic Regression model. - The fitted TF-IDF vectorizer for
emotion, if a separate vectorizer is used. - The trained emotion
Logistic Regression model. - Any additional label encoder or
preprocessing object required by the prediction code.

**Keep each model paired with the exact vectorizer and preprocessing
objects used to train it.** If a label encoder was used, save and load
it too. The prediction application must use the same feature-processing
steps and compatible package versions.

Example layout (rename files to match your actual project):

``` text
sentiment-emotion-analysis/
├── datasets/
│   ├── emotion.csv
│   └── sentiment.csv
├── models/
│   ├── sentiment_vectorizer.pkl
│   ├── sentiment_model.pkl
│   ├── emotion_vectorizer.pkl
│   └── emotion_model.pkl
├── train.py
├── predict.py
├── requirements.txt
└── README.md
```

If your project uses one shared TF-IDF vectorizer, or different
filenames, update this example to reflect your actual saved files. Do
not rename a pickle file unless the loading code is updated as well.

## 5. Prediction workflow

At prediction time, the application should:

1.  Accept a text input from the user.
2.  Load the saved sentiment vectorizer and sentiment model.
3.  Transform the input text with the sentiment vectorizer and predict
    its sentiment.
4.  Load the saved emotion vectorizer and emotion model.
5.  Transform the input text with the emotion vectorizer and predict its
    emotion.
6.  Display both predictions.

Conceptual workflow:

``` text
                 User enters text
                        |
             Text preparation (as trained)
                        |
              +---------+---------+
              |                   |
       Sentiment pipeline    Emotion pipeline
              |                   |
        TF-IDF transform     TF-IDF transform
              |                   |
       Logistic Regression  Logistic Regression
              |                   |
       Sentiment label       Emotion label
              |                   |
              +---------+---------+
                        |
             Display both predictions
```

The two predictions are independent model outputs. A sentiment label and
an emotion label describe different aspects of the same text.

## 6. Installation and environment

Use Python 3 in a virtual environment. From the project directory, run:

``` bash
python -m venv .venv
```

Activate the environment:

**Windows**

``` bash
.venv\\Scripts\\activate
```

**macOS / Linux**

``` bash
source .venv/bin/activate
```

Install the packages used by the project:

``` bash
pip install pandas numpy scikit-learn joblib
```

If your code imports additional packages, install them too and list them
in `requirements.txt`. For reproducibility, record the package versions
from the environment in which the models were trained.

If you maintain a `requirements.txt` file, install from it with:

``` bash
pip install -r requirements.txt
```

## 7. Running the project

The exact commands depend on the filenames and entry points in your
repository.

For example, if your training script is named `train.py`:

``` bash
python train.py
```

If your prediction script is named `predict.py`:

``` bash
python predict.py
```

Update these commands to match the scripts that actually exist in your
project. If the models have already been trained and saved, you may only
need to run the prediction/application script.

## 8. Important implementation notes

-   Fit TF-IDF only on training data to avoid data leakage.
-   Use the saved vectorizer at inference time; do not create a new
    vectorizer for each prediction.
-   Keep the sentiment and emotion model files paired with their correct
    vectorizers.
-   Ensure the input text is cleaned in the same way during training and
    prediction.
-   Check that the target labels are correct and consistently formatted.
-   Pickle files should only be loaded from trusted sources. Loading an
    untrusted `.pkl` file can execute malicious code.
-   Model performance depends on dataset size, label quality, class
    balance, text quality, and the training configuration.

## 9. Limitations

-   The models can only predict classes learned from their training
    datasets.
-   Slang, spelling mistakes, sarcasm, mixed-language text,
    context-dependent meanings, and very short text can reduce
    prediction quality.
-   Emotion and sentiment are not identical. For example, a text can
    express a negative sentiment with an emotion such as anger or
    sadness.
-   Predictions are model estimates and should not be treated as a
    definitive understanding of a person's feelings.

## 10. Future improvements

Possible extensions include: - Add more diverse and balanced training
examples. - Compare Logistic Regression with Naive Bayes, Support Vector
Machines, or transformer-based models. - Tune model hyperparameters
using cross-validation. - Add confidence/probability scores where
supported and calibrated appropriately. - Build a web interface using
Streamlit or Flask. - Add charts to visualise prediction distributions
and model evaluation results. - Support multiple languages with suitable
datasets and preprocessing.

## 11. Conclusion

The **Sentiment and Emotion Analysis Using AI** project applies NLP and
supervised machine learning to analyse text from two perspectives.
TF-IDF converts text into numerical features, while separate Logistic
Regression classifiers predict sentiment and emotion categories. Saving
the trained objects as Pickle files makes it possible to reuse the
models in a prediction application without retraining them each time.

------------------------------------------------------------------------

## Project details to customise

Before publishing this README on GitHub, replace or confirm the
following details:

1.  The exact names of both CSV files.
2.  The exact text and target column names in each dataset.
3.  The actual `.pkl` filenames and whether each task has its own TF-IDF
    vectorizer.
4.  The Python script or application command used to run the project.
5.  The measured evaluation metrics for both models.
6.  Dataset source, creator, licence, and attribution, if applicable.

**Dataset attribution:** Add the original dataset links and their
licences here. Do not claim a dataset is your own if it was obtained
from another source.
