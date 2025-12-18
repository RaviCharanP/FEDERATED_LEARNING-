Federated Learning with Smart Client Scheduling for Privacy-Preserving Medical Data

This project implements a Federated Learning (FL) framework for privacy-preserving
medical image classification using transfer learning and an advanced smart client
scheduling strategy. The system is deployed on an AWS EC2 instance to enable scalable
and distributed training across multiple clients without sharing raw medical data.

The implementation is based on Flower (FLWR), TensorFlow, and MobileNetV2, with a
6-technique scheduler on the server side to selectively aggregate high-quality
client updates.

--------------------------------------------------
KEY FEATURES
--------------------------------------------------
- Privacy-preserving federated learning (no raw data sharing)
- Transfer learning using MobileNetV2 (ImageNet pretrained)
- Smart client scheduling with 6 evaluation techniques
- Out-of-distribution (OOD) client detection
- Data augmentation for small medical datasets
- Server hosted on AWS EC2
- Supports standalone and federated execution

--------------------------------------------------
SYSTEM ARCHITECTURE
--------------------------------------------------
Server:
- Hosted on AWS EC2
- Coordinates federated rounds
- Performs smart client selection and aggregation

Clients:
- Train locally on private medical datasets
- Send only model parameters and metrics
- Raw medical data never leaves client machines

--------------------------------------------------
SMART CLIENT SCHEDULING (SERVER SIDE)
--------------------------------------------------
The server evaluates client updates using the following techniques:

1. Data size-aware weighting
2. Loss-aware client filtering
3. Gradient similarity checking
4. OOD detection using cosine similarity
5. Validation-loss-based filtering
6. Update norm (L2) thresholding

Only selected clients contribute to global model aggregation.

--------------------------------------------------
TECH STACK
--------------------------------------------------
- Python 3.8+
- TensorFlow / Keras
- Flower (flwr)
- PyTorch
- NumPy
- AWS EC2

--------------------------------------------------
PROJECT STRUCTURE
--------------------------------------------------
.
|-- ec2_server.py     : Federated learning server with smart scheduler
|-- ec2_client.py     : Federated learning client with transfer learning
|-- README.txt

--------------------------------------------------
DATASET STRUCTURE (CLIENT SIDE)
--------------------------------------------------
Each client should organize data as:

data_dir/
|-- class_1/
|   |-- image1.jpg
|-- class_2/
|   |-- image1.jpg
|-- class_3/
|   |-- image1.jpg

- Images resized to 224 x 224
- Labels inferred from folder names
- No data is uploaded or shared

--------------------------------------------------
INSTALLATION
--------------------------------------------------
1. Clone the repository
   git clone https://github.com/<your-username>/<repo-name>.git
   cd <repo-name>

2. Create virtual environment (recommended)
   python -m venv venv
   source venv/bin/activate   (Linux / macOS)
   venv\Scripts\activate      (Windows)

3. Install dependencies
   pip install flwr tensorflow torch numpy

--------------------------------------------------
HOW TO EXECUTE THE PROJECT
--------------------------------------------------

STEP 1: START THE FEDERATED SERVER (AWS EC2)

On the EC2 instance:
   python ec2_server.py --host 0.0.0.0 --port 8080 --rounds_per_session 3

Ensure port 8080 is open in the EC2 security group.

--------------------------------------------------

STEP 2: CONFIGURE THE CLIENT

In ec2_client.py, update:
   EC2_SERVER_IP = "<EC2_PUBLIC_IP>"
   EC2_SERVER_PORT = 8080
   DATA_DIR = "<path_to_local_dataset>"

--------------------------------------------------

STEP 3: RUN CLIENT IN STANDALONE MODE (RECOMMENDED)

   python ec2_client.py

Choose:
   0 - Test locally

This verifies dataset loading and model training.

--------------------------------------------------

STEP 4: RUN CLIENT IN FEDERATED MODE

   python ec2_client.py

Choose:
   1 - Federated training

The client connects to the server and participates in FL rounds.

--------------------------------------------------

STEP 5: RUN MULTIPLE CLIENTS

Run clients from:
- Multiple terminals
- Different machines
- Different datasets

--------------------------------------------------
EXPECTED PERFORMANCE
--------------------------------------------------
- Training from scratch: ~85% accuracy
- With transfer learning and augmentation: 92%-94% accuracy
- Improved robustness using smart client scheduling

--------------------------------------------------
SECURITY AND PRIVACY
--------------------------------------------------
- Raw medical data is never shared
- Only model weights and metrics are exchanged
- Suitable for privacy-sensitive medical applications

--------------------------------------------------
FUTURE ENHANCEMENTS
--------------------------------------------------
- Secure aggregation
- Differential privacy
- Docker-based deployment
- Multi-hospital federated setup

--------------------------------------------------
AUTHOR
--------------------------------------------------
Federated learning research project focused on privacy-preserving
medical AI and intelligent client selection.

--------------------------------------------------
LICENSE
--------------------------------------------------
For academic and research use only.
