# Class mapping for the derived CICIoT2023 dataset.
# Source: m-adil-tariq/ciciot2023-intrusion-detection
# File: ciciot_exercise.ipynb
# Supported by third-party evidence; author confirmation pending.

CLASS_NAMES = {
    0: "Benign",
    1: "Brute Force",
    2: "DDoS",
    3: "DoS",
    4: "Mirai",
    5: "Recon",
    6: "Spoofing",
    7: "Web"
}


def get_class_name(label):
    return CLASS_NAMES.get(int(label), "Unknown")


def get_traffic_status(label):
    label = int(label)

    if label not in CLASS_NAMES:
        return "Unknown"

    if label == 0:
        return "Normal Traffic"

    return "Attack Detected"


if __name__ == "__main__":

    print("CLASS MAPPING")
    print("-" * 40)

    for label, name in CLASS_NAMES.items():
        print(f"Class {label}: {name}")

    print("-" * 40)
    print("Class mapping loaded successfully!")