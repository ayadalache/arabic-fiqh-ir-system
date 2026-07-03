import xml.etree.ElementTree as ET
import torch
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
import re


# Load chunks + labels

def load_chunks_labels(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    texts, labels = [], []
    for bab in root.findall(".//bab"):
        bab_title = bab.find("title").text.strip()
        for chunk in bab.findall(".//chunk"):
            text_elem = chunk.find("text")
            if text_elem is not None and text_elem.text:
                texts.append(text_elem.text.strip())
                labels.append(bab_title)
    return texts, labels


# Arabic normalization

def normalize_arabic(text):
    text = re.sub(r"[^\u0600-\u06FF\s]", "", text)  
    text = re.sub(r"\s+", " ", text).strip()
    return text


# Dataset class

class FiqhDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=256):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )
        return {
            "input_ids": enc["input_ids"].squeeze(),
            "attention_mask": enc["attention_mask"].squeeze(),
            "labels": torch.tensor(self.labels[idx])
        }


# Train Transformer

def train_transformer(xml_path, model_name="aubmindlab/bert-base-arabertv02", epochs=5):
    texts, labels = load_chunks_labels(xml_path)
    encoder = LabelEncoder()
    y = encoder.fit_transform(labels)
    X_train, X_test, y_train, y_test = train_test_split(
        texts, y, test_size=0.2, random_state=42, stratify=y
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(encoder.classes_)
    )

    train_dataset = FiqhDataset(X_train, y_train, tokenizer)
    test_dataset = FiqhDataset(X_test, y_test, tokenizer)

    training_args = TrainingArguments(
        output_dir="./results",
        learning_rate=2e-5,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        num_train_epochs=epochs,
        weight_decay=0.01,
        logging_dir="./logs",
        save_strategy="no"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset
    )

    trainer.train()

    preds = trainer.predict(test_dataset)
    y_pred = np.argmax(preds.predictions, axis=1)
    report = classification_report(y_test, y_pred, target_names=encoder.classes_)

    #eval mode for inference
    model.eval()

    return {"model": model, "tokenizer": tokenizer, "label_encoder": encoder, "report": report}


# Predict single text

def predict_text(text, model, tokenizer, label_encoder):
    text = normalize_arabic(text)  

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():  # ensures deterministic inference
        outputs = model(**inputs)
        pred = torch.argmax(outputs.logits, dim=1)

    return label_encoder.inverse_transform(pred.cpu().numpy())[0]
