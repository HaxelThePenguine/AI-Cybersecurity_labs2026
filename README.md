# Applied AI for Cybersecurity

We build ML detectors for network traffic and Windows API-call traces. Our **Politecnico di Torino** team uses **Python, PyTorch, and scikit-learn** to test how class imbalance, feature shortcuts, and distribution shift affect detection.

- **Network intrusion detection.** We used destination-port ablation to uncover a feature shortcut. An early-stopped feedforward network reached **0.9442 test macro-F1** on port-free data. [Notebook](Lab_01/lab1.ipynb) · [Results](Lab_01/NOTES.md#L456-L467)
- **Behavioral malware classification.** We implemented FFNNs and RNN/LSTMs and tested how much call order matters. Our API-call n-gram baseline scored **0.8440 test macro-F1**, dropping to **0.5185** after shuffling the calls. [Notebook](Lab_02/lab2.ipynb) · [Results](Lab_02/LOGBOOK.md#final-test-evaluations)
- **Unsupervised anomaly detection.** We tested One-Class SVM, LOF, and DBSCAN. The One-Class SVM false-positive rate rose from **1.0% on training data to 30.8% on test**, which we traced to a shift in benign traffic. [Notebook](Lab_03/lab3.ipynb) · [Results](Lab_03/NOTES.md#L149-L194)
