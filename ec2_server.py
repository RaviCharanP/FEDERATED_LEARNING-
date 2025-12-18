
import argparse
import json
import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import flwr as fl
import numpy as np
import tensorflow as tf
import torch
import torch.nn.functional as F
from flwr.common import (FitRes, Parameters, Scalar, ndarrays_to_parameters,
                         parameters_to_ndarrays)
from flwr.server.strategy import FedAvg
from tensorflow.keras import layers, models

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Settings
IMG_SIZE = (224, 224)
NUM_CLASSES = 3


def create_transfer_learning_model():
    """
    Create MobileNetV2 transfer learning model
    
    CRITICAL: This MUST match client model exactly!
    """
    logger.info(" Creating MobileNetV2 Transfer Learning model...")
    
    # Load pretrained MobileNetV2
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,
        weights='imagenet'
    )
    
    # Freeze base model
    base_model.trainable = False
    
    # Build model (SAME as client)
    model = models.Sequential([
        layers.Input(shape=(*IMG_SIZE, 3)),
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        layers.Dense(NUM_CLASSES, activation='softmax')
    ])
    
    # Compile
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    total_params = model.count_params()
    trainable_params = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
    frozen_params = total_params - trainable_params
    
    logger.info(f"[OK] Server model created:")
    logger.info(f"   Total parameters: {total_params:,}")
    logger.info(f"   Trainable: {trainable_params:,}")
    logger.info(f"   Frozen (MobileNetV2 base): {frozen_params:,}")
    
    return model


# ============================================================================
#  CLIENT UPDATE DATA STRUCTURE
# ============================================================================

@dataclass
class ClientUpdate:
    """Represents a client's update with metadata"""
    client_id: str
    weights: List[np.ndarray]
    data_size: int
    local_loss: float
    local_accuracy: float
    val_loss: float
    val_accuracy: float
    class_distribution: Dict[str, float]
    num_classes: int


# ============================================================================
#  6-TECHNIQUE FEDERATED SCHEDULER
# ============================================================================

class FedScheduler:
    """
    Advanced 6-Technique Federated Learning Scheduler
    
    Techniques:
    1. Data Size-Aware Scheduling (w_i = n_i / Σn_j)
    2. Loss-Aware Scheduling (a_i = 1/(L_i+ε), reject if L_i > t_L)
    3. Gradient Similarity Scheduling (cos(DW_i, DW_mean))
    4. OOD Detection - Cosine Similarity (reject if cos < t_s)
    5. OOD Detection - Validation Loss (reject if val_loss too high)
    6. OOD Detection - Norm Thresholding (reject if ||DW_i|| > t_N)
    
    Combined Score: λ1·w + λ2·â + λ3·b̂ - λ4·(N/t_N)
    """
    
    def __init__(self, config: Dict):
        self.config = config
        self.round_count = 0
        
        logger.info("\n" + "="*35)
        logger.info(" ADVANCED FEDERATED SCHEDULER INITIALIZED")
        logger.info("="*35)
        logger.info(" Scheduling Techniques:")
        logger.info("  [1] Data Size-Aware Scheduling (omega_i)")
        logger.info("  [2] Loss-Aware Scheduling (alpha_i)")
        logger.info("  [3] Gradient Similarity Scheduling (beta_i)")
        logger.info("  [4] OOD Detection - Cosine Similarity")
        logger.info("  [5] OOD Detection - Validation Loss")
        logger.info("  [6] OOD Detection - Norm Thresholding")
        logger.info("="*35)
    
    def compute_data_size_weights(self, updates: List[ClientUpdate]) -> Dict[str, float]:
        """
        Technique 1: Data Size-Aware Weighting
        Formula: w_i = n_i / Σn_j
        """
        total_samples = sum(u.data_size for u in updates)
        weights = {}
        
        logger.info("\n TECHNIQUE 1: Data Size-Aware Weighting")
        for update in updates:
            weight = update.data_size / total_samples
            weights[update.client_id] = weight
            logger.info(f"  {update.client_id}: {update.data_size} samples → weight={weight:.4f}")
        
        return weights
    
    def compute_loss_weights(self, updates: List[ClientUpdate]) -> Tuple[Dict[str, float], List[str]]:
        """
        Technique 2: Loss-Aware Scheduling
        Formula: a_i = 1/(L_i+ε), reject if L_i > t_L
        """
        epsilon = 1e-5
        max_loss_threshold = self.config.get('max_loss_threshold', 2.5)
        
        logger.info("\n TECHNIQUE 2: Loss-Aware Weighting")
        
        rejected = []
        alphas = {}
        
        for update in updates:
            if update.local_loss > max_loss_threshold:
                logger.info(f"  [FAIL] {update.client_id}: REJECTED (loss={update.local_loss:.4f} > {max_loss_threshold})")
                rejected.append(update.client_id)
            else:
                alpha = 1.0 / (update.local_loss + epsilon)
                alphas[update.client_id] = alpha
                logger.info(f"  [OK] {update.client_id}: loss={update.local_loss:.4f}, acc={update.local_accuracy*100:.1f}% → a={alpha:.4f}")
        
        # Normalize
        if alphas:
            total_alpha = sum(alphas.values())
            normalized = {k: v / total_alpha for k, v in alphas.items()}
            return normalized, rejected
        
        return {}, rejected
    
    def compute_gradient_similarity(self, updates: List[ClientUpdate], 
                                    global_weights: List[np.ndarray]) -> Tuple[Dict[str, float], List[str]]:
        """
        Technique 3 & 4: Gradient Similarity Filtering + OOD Detection
        Formula: dW_i = W_i - W_global, s_i = cos(dW_i, dW_mean)
        """
        min_cosine_similarity = self.config.get('min_cosine_similarity', 0.2)
        
        logger.info("\n TECHNIQUE 3: Gradient Similarity Filtering")
        
        # Compute gradients (client_weights - global_weights)
        gradients = []
        for update in updates:
            grad = [c - g for c, g in zip(update.weights, global_weights)]
            gradients.append(grad)
        
        # Compute mean gradient
        mean_gradient = []
        for i in range(len(gradients[0])):
            mean_g = np.mean([g[i] for g in gradients], axis=0)
            mean_gradient.append(mean_g)
        
        # Compute cosine similarity using PyTorch
        similarities = {}
        rejected = []
        
        for update, gradient in zip(updates, gradients):
            # Flatten gradients for cosine similarity
            client_flat = torch.cat([torch.from_numpy(g.flatten()).float() for g in gradient])
            mean_flat = torch.cat([torch.from_numpy(g.flatten()).float() for g in mean_gradient])
            
            # Cosine similarity
            cos_sim = F.cosine_similarity(client_flat.unsqueeze(0), mean_flat.unsqueeze(0))
            sim_value = float(cos_sim.item())
            
            if sim_value < min_cosine_similarity:
                logger.info(f"  [FAIL] {update.client_id}: REJECTED (similarity={sim_value:.4f} < {min_cosine_similarity})")
                rejected.append(update.client_id)
            else:
                similarities[update.client_id] = sim_value
                logger.info(f"  [OK] {update.client_id}: similarity={sim_value:.4f}")
        
        # Normalize similarities for scoring
        if similarities:
            positive_sims = {k: max(0, v) for k, v in similarities.items()}
            total_sim = sum(positive_sims.values())
            if total_sim > 0:
                normalized = {k: v / total_sim for k, v in positive_sims.items()}
            else:
                normalized = {k: 1.0 / len(positive_sims) for k in positive_sims}
            return normalized, rejected
        
        return {}, rejected
    
    def compute_update_norms(self, updates: List[ClientUpdate], 
                            global_weights: List[np.ndarray]) -> Tuple[Dict[str, float], List[str]]:
        """
        Technique 6: OOD Detection - Norm Thresholding
        Formula: N_i = ||DW_i||_2, reject if N_i > t_N
        """
        max_norm = self.config.get('max_update_norm', 15.0)
        
        logger.info("\n TECHNIQUE 4: Norm-Based OOD Detection")
        
        norms = {}
        rejected = []
        
        for update in updates:
            # Compute gradient
            gradient = [c - g for c, g in zip(update.weights, global_weights)]
            
            # Compute L2 norm using PyTorch
            grad_flat = torch.cat([torch.from_numpy(g.flatten()).float() for g in gradient])
            norm = float(grad_flat.norm(p=2).item())
            
            if norm > max_norm:
                logger.info(f"  [FAIL] {update.client_id}: REJECTED (norm={norm:.4f} > {max_norm})")
                rejected.append(update.client_id)
            else:
                norms[update.client_id] = norm
                logger.info(f"  [OK] {update.client_id}: norm={norm:.4f}")
        
        return norms, rejected
    
    def validate_client_update(self, update: ClientUpdate) -> bool:
        """
        Technique 5: OOD Detection - Validation-Based
        Check if validation performance is reasonable
        """
        max_val_loss_increase = self.config.get('max_val_loss_increase', 0.5)
        min_val_accuracy = self.config.get('min_val_accuracy', 0.15)
        max_val_loss = self.config.get('max_val_loss', 5.0)
        
        # Check validation loss vs training loss
        val_loss_increase = update.val_loss - update.local_loss
        if val_loss_increase > max_val_loss_increase:
            return False
        
        # Check absolute validation loss threshold
        if update.val_loss > max_val_loss:
            return False
        
        # Check minimum accuracy
        if update.val_accuracy < min_val_accuracy:
            return False
        
        return True
    
    def detect_ood_clients(self, updates: List[ClientUpdate]) -> List[str]:
        """
        Technique 6: Class Distribution OOD Detection
        Detect clients with suspicious class distributions
        """
        min_classes = self.config.get('min_classes_required', 2)
        max_imbalance = self.config.get('max_class_imbalance', 0.95)
        
        logger.info("\n[CHECK]️  TECHNIQUE 6: Class Distribution OOD Detection")
        
        rejected = []
        
        for update in updates:
            # Check number of classes
            if update.num_classes < min_classes:
                logger.info(f"  [FAIL] {update.client_id}: Too few classes ({update.num_classes})")
                rejected.append(update.client_id)
                continue
            
            # Check class imbalance - only if distribution exists and is not empty
            if update.class_distribution and len(update.class_distribution) > 0:
                max_proportion = max(update.class_distribution.values())
                if max_proportion > max_imbalance:
                    logger.info(f"  [FAIL] {update.client_id}: Too imbalanced (max={max_proportion:.2f})")
                    rejected.append(update.client_id)
                    continue
                logger.info(f"  [OK] {update.client_id}: {update.num_classes} classes, max_prop={max_proportion:.2f}")
            else:
                logger.info(f"  [OK] {update.client_id}: {update.num_classes} classes (no distribution data)")
        
        return rejected
    
    def calculate_combined_score(self, update: ClientUpdate,
                                 data_weights: Dict[str, float],
                                 loss_weights: Dict[str, float],
                                 grad_weights: Dict[str, float],
                                 norms: Dict[str, float]) -> float:
        """
        Combined Scoring Formula:
        Score_i = λ1·w_i + λ2·â_i + λ3·b̂_i + λ4·(1 - min(N_i/t_N, 1.0))
        
        Ensures scores stay positive and normalized in [0, 1] range.
        Norm penalty is transformed so high norms reduce score smoothly.
        """
        client_id = update.client_id
        
        data_weight = data_weights.get(client_id, 0)
        loss_weight = loss_weights.get(client_id, 0)
        grad_weight = grad_weights.get(client_id, 0)
        norm_value = norms.get(client_id, 0)
        
        # Weights - now sum to 1.0 for normalized scoring
        lambda1 = self.config.get('data_weight', 0.30)
        lambda2 = self.config.get('loss_weight', 0.25)
        lambda3 = self.config.get('gradient_weight', 0.30)
        lambda4 = self.config.get('norm_penalty_weight', 0.15)
        max_norm = self.config.get('max_update_norm', 15.0)
        
        # Norm penalty: cap at 1.0 to prevent excessive punishment
        norm_penalty = min(norm_value / max_norm, 1.0)
        norm_bonus = 1.0 - norm_penalty  # Higher norms → lower bonus
        
        # Combined score: all components additive and positive
        score = (
            lambda1 * data_weight +
            lambda2 * loss_weight +
            lambda3 * grad_weight +
            lambda4 * norm_bonus
        )
        
        return score
    
    def evaluate_client_for_aggregation(self, update: ClientUpdate, 
                                        global_weights: List[np.ndarray]) -> Tuple[bool, Dict[str, any]]:
        """
        Comprehensive client evaluation for aggregation decision
        Returns: (decision: bool, details: Dict)
        decision=True means ACCEPT for aggregation
        decision=False means REJECT from aggregation
        """
        client_id = update.client_id
        rejection_reasons = []
        acceptance_reasons = []
        
        logger.info("\n" + "="*70)
        logger.info(f" EVALUATING CLIENT {client_id} FOR AGGREGATION")
        logger.info("="*70)
        
        # Technique 1: Data Size Check
        logger.info("\n[TECHNIQUE 1] Data Size-Aware Check:")
        min_samples = self.config.get('min_samples', 20)
        if update.data_size < min_samples:
            logger.info(f"  [FAIL] REJECTED: Too few samples ({update.data_size} < {min_samples})")
            rejection_reasons.append(f"Data: Only {update.data_size} samples (min: {min_samples})")
        else:
            logger.info(f"  [OK] PASSED: {update.data_size} samples (min: {min_samples})")
            acceptance_reasons.append(f"Data: {update.data_size} samples sufficient")
        
        # Technique 2: Loss-Aware Check
        logger.info("\n[TECHNIQUE 2] Loss-Aware Check:")
        max_loss_threshold = self.config.get('max_loss_threshold', 2.5)
        if update.local_loss > max_loss_threshold:
            logger.info(f"  [FAIL] REJECTED: Loss too high ({update.local_loss:.4f} > {max_loss_threshold})")
            rejection_reasons.append(f"Loss: {update.local_loss:.4f} > threshold {max_loss_threshold}")
        else:
            logger.info(f"  [OK] PASSED: Loss acceptable ({update.local_loss:.4f} <= {max_loss_threshold})")
            acceptance_reasons.append(f"Loss: {update.local_loss:.4f} acceptable")
        
        # Technique 3 & 4: Gradient Similarity Check
        logger.info("\n[TECHNIQUE 3 & 4] Gradient Similarity Check:")
        min_cosine_similarity = self.config.get('min_cosine_similarity', 0.2)
        
        gradient = [c - g for c, g in zip(update.weights, global_weights)]
        client_flat = torch.cat([torch.from_numpy(g.flatten()).float() for g in gradient])
        
        # Compute mean gradient for comparison
        all_gradients = []
        for uw in [update]:
            g = [c - gw for c, gw in zip(uw.weights, global_weights)]
            all_gradients.append(g)
        
        mean_gradient = []
        for i in range(len(all_gradients[0])):
            mean_g = np.mean([g[i] for g in all_gradients], axis=0)
            mean_gradient.append(mean_g)
        
        mean_flat = torch.cat([torch.from_numpy(g.flatten()).float() for g in mean_gradient])
        cos_sim = F.cosine_similarity(client_flat.unsqueeze(0), mean_flat.unsqueeze(0))
        sim_value = float(cos_sim.item())
        
        if sim_value < min_cosine_similarity:
            logger.info(f"  [FAIL] REJECTED: Low gradient similarity ({sim_value:.4f} < {min_cosine_similarity})")
            rejection_reasons.append(f"Gradient: Similarity {sim_value:.4f} too low")
        else:
            logger.info(f"  [OK] PASSED: Gradient similarity acceptable ({sim_value:.4f} >= {min_cosine_similarity})")
            acceptance_reasons.append(f"Gradient: Similarity {sim_value:.4f} acceptable")
        
        # Technique 5: Validation Loss Check
        logger.info("\n[TECHNIQUE 5] Validation Loss Check:")
        max_val_loss = self.config.get('max_val_loss', 5.0)
        min_val_accuracy = self.config.get('min_val_accuracy', 0.15)
        max_val_loss_increase = self.config.get('max_val_loss_increase', 0.5)
        
        val_loss_increase = update.val_loss - update.local_loss
        
        if update.val_loss > max_val_loss:
            logger.info(f"  [FAIL] REJECTED: Validation loss too high ({update.val_loss:.4f} > {max_val_loss})")
            rejection_reasons.append(f"Val Loss: {update.val_loss:.4f} > {max_val_loss}")
        elif update.val_accuracy < min_val_accuracy:
            logger.info(f"  [FAIL] REJECTED: Validation accuracy too low ({update.val_accuracy:.4f} < {min_val_accuracy})")
            rejection_reasons.append(f"Val Acc: {update.val_accuracy:.4f} < {min_val_accuracy}")
        elif val_loss_increase > max_val_loss_increase:
            logger.info(f"  [FAIL] REJECTED: Overfitting detected ({val_loss_increase:.4f} > {max_val_loss_increase})")
            rejection_reasons.append(f"Overfitting: Val loss increase {val_loss_increase:.4f}")
        else:
            logger.info(f"  [OK] PASSED: Validation metrics acceptable (loss: {update.val_loss:.4f}, acc: {update.val_accuracy*100:.1f}%)")
            acceptance_reasons.append(f"Validation: Loss {update.val_loss:.4f}, Acc {update.val_accuracy*100:.1f}%")
        
        # Technique 6: Update Norm Check
        logger.info("\n[TECHNIQUE 6] Update Norm (OOD) Check:")
        max_norm = self.config.get('max_update_norm', 15.0)
        
        grad_flat = torch.cat([torch.from_numpy(g.flatten()).float() for g in gradient])
        norm = float(grad_flat.norm(p=2).item())
        
        if norm > max_norm:
            logger.info(f"  [FAIL] REJECTED: Update norm too large ({norm:.4f} > {max_norm})")
            rejection_reasons.append(f"Norm: {norm:.4f} > {max_norm}")
        else:
            logger.info(f"  [OK] PASSED: Update norm acceptable ({norm:.4f} <= {max_norm})")
            acceptance_reasons.append(f"Norm: {norm:.4f} acceptable")
        
        # Technique 7: Class Distribution Check
        logger.info("\n[TECHNIQUE 7] Class Distribution Check:")
        min_classes = self.config.get('min_classes_required', 2)
        max_imbalance = self.config.get('max_class_imbalance', 0.95)
        
        if update.num_classes < min_classes:
            logger.info(f"  [FAIL] REJECTED: Too few classes ({update.num_classes} < {min_classes})")
            rejection_reasons.append(f"Classes: Only {update.num_classes} classes")
        elif update.class_distribution and len(update.class_distribution) > 0:
            max_proportion = max(update.class_distribution.values())
            if max_proportion > max_imbalance:
                logger.info(f"  [FAIL] REJECTED: Class imbalance too high ({max_proportion:.2f} > {max_imbalance})")
                rejection_reasons.append(f"Imbalance: {max_proportion:.2f} > {max_imbalance}")
            else:
                logger.info(f"  [OK] PASSED: Class distribution balanced (max: {max_proportion:.2f})")
                acceptance_reasons.append(f"Classes: {update.num_classes} classes, balanced")
        else:
            logger.info(f"  [OK] PASSED: {update.num_classes} classes")
            acceptance_reasons.append(f"Classes: {update.num_classes} classes")
        
        # Final Decision
        logger.info("\n" + "="*70)
        logger.info(" DECISION SUMMARY")
        logger.info("="*70)
        
        accept = len(rejection_reasons) == 0
        
        if accept:
            logger.info(f"\n[OK][OK][OK] ACCEPTED FOR AGGREGATION [OK][OK][OK]")
            logger.info(f"Client {client_id} will be included in model aggregation\n")
            for reason in acceptance_reasons:
                logger.info(f"  [OK] {reason}")
        else:
            logger.info(f"\n[FAIL][FAIL][FAIL] REJECTED FROM AGGREGATION [FAIL][FAIL][FAIL]")
            logger.info(f"Client {client_id} will NOT be included in model aggregation\n")
            for reason in rejection_reasons:
                logger.info(f"  [FAIL] {reason}")
        
        logger.info("="*70 + "\n")
        
        return accept, {
            "client_id": client_id,
            "accepted": accept,
            "acceptance_reasons": acceptance_reasons,
            "rejection_reasons": rejection_reasons,
            "metrics": {
                "loss": update.local_loss,
                "accuracy": update.local_accuracy,
                "val_loss": update.val_loss,
                "val_accuracy": update.val_accuracy,
                "data_size": update.data_size,
                "num_classes": update.num_classes,
                "gradient_similarity": sim_value
            }
        }
    
    def select_clients(self, updates: List[ClientUpdate], 
                      global_weights: List[np.ndarray],
                      num_clients_to_select: int) -> List[ClientUpdate]:
        """
        Main scheduler pipeline: Evaluate each client and decide acceptance/rejection
        """
        self.round_count += 1
        
        logger.info("\n" + "="*70)
        logger.info(f" SCHEDULER ROUND {self.round_count} - EVALUATING ALL CLIENTS")
        logger.info("="*70)
        logger.info(f"Total clients received: {len(updates)}\n")
        
        if not updates:
            logger.warning("No client updates to process!")
            return []
        
        # Evaluate each client comprehensively
        accepted_clients = []
        rejected_clients = []
        evaluation_details = []
        
        for update in updates:
            accept, details = self.evaluate_client_for_aggregation(update, global_weights)
            evaluation_details.append(details)
            
            if accept:
                accepted_clients.append(update)
            else:
                rejected_clients.append(update)
        
        # Summary Report
        logger.info("\n" + "="*70)
        logger.info(" AGGREGATION DECISION SUMMARY")
        logger.info("="*70)
        logger.info(f"\nTotal Clients Evaluated: {len(updates)}")
        logger.info(f"Accepted for Aggregation: {len(accepted_clients)}")
        logger.info(f"Rejected from Aggregation: {len(rejected_clients)}\n")
        
        if accepted_clients:
            logger.info(" ACCEPTED CLIENTS (will be aggregated):")
            for i, client in enumerate(accepted_clients, 1):
                logger.info(f"   {i}. {client.client_id}")
                logger.info(f"      Loss: {client.local_loss:.4f}, Acc: {client.local_accuracy*100:.1f}%")
                logger.info(f"      Samples: {client.data_size}")
        
        if rejected_clients:
            logger.info("\n REJECTED CLIENTS (will NOT be aggregated):")
            for i, client in enumerate(rejected_clients, 1):
                details = next(d for d in evaluation_details if d['client_id'] == client.client_id)
                logger.info(f"   {i}. {client.client_id}")
                for reason in details['rejection_reasons']:
                    logger.info(f"      [FAIL] {reason}")
        
        logger.info("="*70 + "\n")
        
        # Use accepted clients for aggregation
        if not accepted_clients:
            logger.warning(" WARNING: All clients rejected! Using rejected clients anyway...")
            accepted_clients = updates
        
        return accepted_clients

    
    def aggregate_updates(self, selected_updates: List[ClientUpdate]) -> List[np.ndarray]:
        """
        Aggregate selected client updates with data-size weighting
        """
        if not selected_updates:
            logger.warning("[WARN]️  No clients to aggregate!")
            return None
        
        logger.info("\n AGGREGATING SELECTED CLIENTS")
        
        # Compute aggregation weights (data-size based)
        total_samples = sum(u.data_size for u in selected_updates)
        weights = {u.client_id: u.data_size / total_samples for u in selected_updates}
        
        # Aggregate
        num_layers = len(selected_updates[0].weights)
        aggregated_weights = []
        
        for layer_idx in range(num_layers):
            layer_sum = np.zeros_like(selected_updates[0].weights[layer_idx])
            for update in selected_updates:
                weight = weights[update.client_id]
                layer_sum += update.weights[layer_idx] * weight
            aggregated_weights.append(layer_sum)
        
        logger.info(f"[OK] Aggregated {len(selected_updates)} clients")
        for update in selected_updates:
            weight = weights[update.client_id]
            logger.info(f"   {update.client_id}: weight={weight:.4f}, acc={update.local_accuracy*100:.1f}%")
        
        return aggregated_weights


# ============================================================================
#  CUSTOM FEDERATED STRATEGY WITH SCHEDULER
# ============================================================================

class MedicalFLStrategy(FedAvg):
    """Custom strategy using 6-technique scheduler"""
    
    def __init__(self, model, scheduler_config, **kwargs):
        super().__init__(**kwargs)
        self.model = model
        self.scheduler = FedScheduler(scheduler_config)
        self.round_count = 0
        self.round_accuracies = []  # Track accuracy per round
        self.round_losses = []  # Track loss per round
        self.total_clients_accepted = 0  # Session-wide accepted count
        self.total_clients_rejected = 0  # Session-wide rejected count
    
    def aggregate_fit(self, server_round, results, failures):
        """Aggregate using smart scheduler"""
        self.round_count = server_round
        
        logger.info("\n" + ""*35)
        logger.info(" AGGREGATION PHASE")
        logger.info(""*35)
        
        if not results:
            logger.warning("[WARN]️  No results to aggregate!")
            return None, {}
        
        # Get current global weights
        global_weights = self.model.get_weights()
        
        # Convert results to ClientUpdate objects
        updates = []
        for client, fit_res in results:
            # Get client ID - Flower provides client.cid as integer or string
            client_id = str(client.cid) if hasattr(client, 'cid') else f"client_{id(client)}"
            
            # Get metrics
            metrics = fit_res.metrics
            loss = metrics.get('loss', 0.0)
            accuracy = metrics.get('accuracy', 0.0)
            val_loss = metrics.get('val_loss', 0.0)
            val_acc = metrics.get('val_accuracy', 0.0)
            num_samples = metrics.get('num_samples', fit_res.num_examples)
            
            # Parse class distribution
            class_dist_json = metrics.get('class_distribution', '{}')
            try:
                class_dist = json.loads(class_dist_json)
            except:
                class_dist = {}
            
            num_classes = metrics.get('num_classes', len(class_dist))
            
            # Create ClientUpdate
            update = ClientUpdate(
                client_id=client_id,
                weights=parameters_to_ndarrays(fit_res.parameters),
                data_size=num_samples,
                local_loss=loss,
                local_accuracy=accuracy,
                val_loss=val_loss,
                val_accuracy=val_acc,
                class_distribution=class_dist,
                num_classes=num_classes
            )
            updates.append(update)
        
        # Use scheduler to select and aggregate
        selected_updates = self.scheduler.select_clients(
            updates, 
            global_weights, 
            num_clients_to_select=len(updates)
        )
        
        # Track accepted/rejected for session summary
        self.total_clients_accepted += len(selected_updates)
        self.total_clients_rejected += (len(updates) - len(selected_updates))
        
        if not selected_updates:
            logger.warning("No clients selected! Using fallback...")
            return super().aggregate_fit(server_round, results, failures)
        
        logger.info("\n" + "="*70)
        logger.info(" PROCEEDING WITH AGGREGATION")
        logger.info("="*70)
        logger.info(f"Number of accepted clients: {len(selected_updates)}")
        logger.info("="*70 + "\n")
        
        # Aggregate selected
        aggregated_weights = self.scheduler.aggregate_updates(selected_updates)
        
        if aggregated_weights is None:
            return super().aggregate_fit(server_round, results, failures)
        
        # Convert to Parameters
        parameters_aggregated = ndarrays_to_parameters(aggregated_weights)
        
        # Compute weighted average of CLIENT accuracies
        total_examples = sum(u.data_size for u in selected_updates)
        weighted_acc = sum(u.local_accuracy * u.data_size for u in selected_updates) / total_examples
        weighted_loss = sum(u.local_loss * u.data_size for u in selected_updates) / total_examples
        
        metrics_aggregated = {
            "loss": weighted_loss,
            "accuracy": weighted_acc,
            "total_examples": total_examples
        }
        
        logger.info("=" * 70)
        logger.info(" GLOBAL MODEL AFTER AGGREGATION")
        logger.info("=" * 70)
        logger.info(f"Aggregated Accuracy: {weighted_acc:.4f} ({weighted_acc*100:.2f}%)")
        logger.info(f"Aggregated Loss: {weighted_loss:.4f}")
        logger.info(f"Total Training Examples: {total_examples}")
        logger.info("=" * 70 + "\n")
        
        # Track metrics per round
        self.round_accuracies.append(weighted_acc)
        self.round_losses.append(weighted_loss)
        
        return parameters_aggregated, metrics_aggregated


# ============================================================================
#  MAIN SERVER
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='FL Server with Transfer Learning & Scheduler')
    parser.add_argument('--rounds_per_session', type=int, default=3, help='Rounds per session')
    parser.add_argument('--min_clients', type=int, default=1, help='Minimum clients required')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Server host (0.0.0.0 for all interfaces)')
    parser.add_argument('--port', type=int, default=8080, help='Server port')
    args = parser.parse_args()
    
    server_address = f"{args.host}:{args.port}"
    
    print("\n" + ""*35)
    print(" ADVANCED FEDERATED LEARNING SERVER")
    print(" Transfer Learning + 6-Technique Scheduler")
    print(" FIXED: Correct accuracy display")
    print(""*35)
    print(f"️  Model: MobileNetV2 (Transfer Learning)")
    print(f"️  Classes: {NUM_CLASSES}")
    print(f" Rounds/Session: {args.rounds_per_session}")
    print(f" Min Clients: {args.min_clients}")
    print(f" Server Host: {args.host}")
    print(f" Server Port: {args.port}")
    print(f" Full Address: {server_address}")
    print(""*35)
    
    # Scheduler config (optimal for medical images)
    scheduler_config = {
        "max_loss_threshold": 2.5,
        "loss_weight": 0.25,
        "min_samples": 20,
        "preferred_samples": 150,
        "data_weight": 0.30,
        "min_cosine_similarity": 0.2,
        "gradient_weight": 0.30,
        "max_update_norm": 15.0,
        "norm_penalty_weight": 0.15,
        "max_val_loss_increase": 0.5,
        "max_val_loss": 5.0,
        "min_val_accuracy": 0.15,
        "min_classes_required": 2,
        "max_class_imbalance": 0.95,
    }
    
    session_count = 0
    
    while True:
        session_count += 1
        
        logger.info("\n⏳ WAITING FOR CLIENTS...")
        logger.info(" Initializing model...")
        
        # Create transfer learning model (MATCHES CLIENT)
        model = create_transfer_learning_model()
        
        # Get initial parameters
        initial_parameters = ndarrays_to_parameters(model.get_weights())
        
        # Create strategy with scheduler
        strategy = MedicalFLStrategy(
            model=model,
            scheduler_config=scheduler_config,
            min_fit_clients=args.min_clients,
            min_evaluate_clients=args.min_clients,
            min_available_clients=args.min_clients,
            initial_parameters=initial_parameters
            # Removed fit_metrics_aggregation_fn and evaluate_metrics_aggregation_fn
            # because aggregate_fit() already computes correct weighted averages
        )
        
        logger.info("[OK] Model and scheduler initialized")
        
        # Server config - set reasonable timeouts
        config = fl.server.ServerConfig(
            num_rounds=args.rounds_per_session,
            round_timeout=600.0  # 10 minutes per round (adjust based on your needs)
        )
        
        logger.info("\n" + "="*70)
        logger.info(f" SESSION #{session_count} STARTING")
        logger.info(f"Will complete exactly {args.rounds_per_session} rounds")
        logger.info("="*70)
        
        # Start server
        history = fl.server.start_server(
            server_address=server_address,
            config=config,
            strategy=strategy
        )
        
        # FIXED: Correct way to access training accuracy
        logger.info("\n" + "="*70)
        logger.info(f" SESSION {session_count} COMPLETED!")
        logger.info("="*70)
        
        # Get final accuracy from strategy tracking
        if hasattr(strategy, 'round_accuracies') and strategy.round_accuracies:
            final_acc = strategy.round_accuracies[-1]
            final_loss = strategy.round_losses[-1]
            
            logger.info("\n" + "="*70)
            logger.info(" FINAL GLOBAL MODEL PERFORMANCE")
            logger.info("="*70)
            logger.info(f"[OK] Final Aggregated Accuracy: {final_acc:.4f} ({final_acc*100:.2f}%)")
            logger.info(f"[OK] Final Aggregated Loss: {final_loss:.4f}")
            logger.info("\n ACCURACY PROGRESSION BY ROUND:")
            for round_num, acc in enumerate(strategy.round_accuracies, 1):
                loss = strategy.round_losses[round_num - 1]
                logger.info(f"   Round {round_num}: Accuracy={acc*100:.2f}%, Loss={loss:.4f}")
            logger.info("="*70)
        else:
            logger.warning("[WARN]  No accuracy metrics available")
        
        # SESSION STATISTICS
        logger.info("\n" + "="*70)
        logger.info(" SESSION CLIENT AGGREGATION STATISTICS")
        logger.info("="*70)
        logger.info(f"[OK] Total Clients Evaluated: {strategy.total_clients_accepted + strategy.total_clients_rejected}")
        logger.info(f"[OK] Clients Accepted for Aggregation: {strategy.total_clients_accepted}")
        logger.info(f"[FAIL] Clients Rejected from Aggregation: {strategy.total_clients_rejected}")
        
        if (strategy.total_clients_accepted + strategy.total_clients_rejected) > 0:
            acceptance_rate = (strategy.total_clients_accepted / (strategy.total_clients_accepted + strategy.total_clients_rejected)) * 100
            logger.info(f"[STAT] Acceptance Rate: {acceptance_rate:.1f}%")
        logger.info("="*70)
        
        logger.info("\n[OK] Session complete. Ready for next...")


if __name__ == "__main__":
    main()