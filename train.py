import os
import argparse
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score
from torch_geometric.transforms import RandomLinkSplit

# Import our customized modules
from data_loader import get_mappings_and_graph
from model import PrimeKGGNN

# Import plotting engine from centralized visualization.py
from visualization import plot_training_curves

# Import config constants
from config import (
    RAW_DATA_PATH, MODEL_CHECKPOINT_PATH, TRAINING_PLOT_PATH,
    EMBEDDING_DIM, HIDDEN_DIM, OUT_DIM, DROPOUT_RATE,
    LEARNING_RATE, WEIGHT_DECAY, EPOCHS, VAL_SPLIT, TEST_SPLIT
)

def evaluate(model, data, src_type='drug', dst_type='disease', rel_type='indication'):
    """
    Evaluates the model on the validation or test split.
    Computes and returns the binary cross-entropy loss, ROC-AUC, and PR-AUC.
    """
    model.eval()
    with torch.no_grad():
        edge_label_index = data[src_type, rel_type, dst_type].edge_label_index
        edge_label = data[src_type, rel_type, dst_type].edge_label
        
        # Forward pass to obtain raw score logits
        scores = model(
            data.x_dict, 
            data.edge_index_dict, 
            edge_label_index,
            src_type=src_type, 
            dst_type=dst_type
        )
        
        # Calculate BCE loss on the evaluation set
        loss = F.binary_cross_entropy_with_logits(scores, edge_label)
        
        # Apply sigmoid to convert logits into probabilities
        preds = torch.sigmoid(scores).cpu().numpy()
        edge_label_np = edge_label.cpu().numpy()
        
        # Compute metrics
        auc = roc_auc_score(edge_label_np, preds)
        ap = average_precision_score(edge_label_np, preds)
        
    return loss.item(), auc, ap

def train_pipeline(args):
    print("--- Starting PrimeKG GNN Training Pipeline ---")
    
    # BLOCK 1: DATA LOADING
    # Loads preprocessed graph data from the cache (or raw CSV if first run)
    data, mappings = get_mappings_and_graph(args.data_path, embed_dim=args.embed_dim)
    
    # BLOCK 2: TRAIN-VALIDATION-TEST SPLITTING
    # RandomLinkSplit partitions edges into Train (70%), Val (15%), and Test (15%).
    # It removes validation/test edges from the message passing graph during training
    # to guarantee there is zero data leakage.
    print("Splitting edges for training, validation, and testing...")
    link_splitter = RandomLinkSplit(
        num_val=args.val_split,
        num_test=args.test_split,
        is_undirected=False,
        edge_types=[('drug', 'indication', 'disease')],
        rev_edge_types=[('disease', 'rev_indication', 'drug')],
        neg_sampling_ratio=1.0,  # 1 negative (non-treatment) per positive (treatment) edge
        add_negative_train_samples=True
    )
    
    train_data, val_data, test_data = link_splitter(data)
    
    print(f"  Train edges: {train_data['drug', 'indication', 'disease'].edge_label.size(0)}")
    print(f"  Val edges: {val_data['drug', 'indication', 'disease'].edge_label.size(0)}")
    print(f"  Test edges: {test_data['drug', 'indication', 'disease'].edge_label.size(0)}")
    
    # BLOCK 3: HARDWARE & MODEL SETUP
    print("Initializing model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = PrimeKGGNN(
        metadata=data.metadata(),
        in_channels=args.embed_dim,
        hidden_channels=args.hidden_dim,
        out_channels=args.out_dim,
        dropout=args.dropout
    ).to(device)
    
    # Move datasets to device
    train_data = train_data.to(device)
    val_data = val_data.to(device)
    test_data = test_data.to(device)
    
    # BLOCK 4: OPTIMIZER & LOSS FUNCTION setup
    # Adam optimizer with L2 regularization (weight decay)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    # BLOCK 5: SCHEDULER setup
    # ReduceLROnPlateau reduces learning rate by half (factor=0.5) if the validation ROC-AUC
    # fails to improve for 3 epochs (patience=3).
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='max', 
        factor=0.5, 
        patience=args.lr_patience
    )
    
    # Lists to log metrics for plotting
    train_losses = []
    val_losses = []
    val_aucs = []
    val_aps = []
    
    # Early stopping variables
    best_val_auc = 0.0
    patience_counter = 0
    
    # BLOCK 6: TRAINING & VALIDATION LOOP
    print(f"Starting training for {args.epochs} epochs...")
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        
        edge_label_index = train_data['drug', 'indication', 'disease'].edge_label_index
        edge_label = train_data['drug', 'indication', 'disease'].edge_label
        
        # Forward pass (GNN message aggregation + MLP decoding)
        scores = model(
            train_data.x_dict, 
            train_data.edge_index_dict, 
            edge_label_index,
            src_type='drug', 
            dst_type='disease'
        )
        
        # Compute binary classification loss using logits (BCE Loss)
        loss = F.binary_cross_entropy_with_logits(scores, edge_label)
        loss.backward()
        optimizer.step()
        
        # Run validation evaluation
        val_loss, val_auc, val_ap = evaluate(model, val_data)
        
        # Log values
        train_losses.append(loss.item())
        val_losses.append(val_loss)
        val_aucs.append(val_auc)
        val_aps.append(val_ap)
        
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch:02d} | Train Loss: {loss.item():.4f} | Val Loss: {val_loss:.4f} | Val ROC-AUC: {val_auc:.4f} | Val PR-AUC (AP): {val_ap:.4f} | LR: {current_lr:.5f}")
        
        # BLOCK 7: SCHEDULER UPDATE
        scheduler.step(val_auc)
        
        # BLOCK 8: MODEL CHECKPOINTING & EARLY STOPPING
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            patience_counter = 0
            os.makedirs(os.path.dirname(args.model_path), exist_ok=True)
            torch.save(model.state_dict(), args.model_path)
            print(f"  --> Saved new best model checkpoint to {args.model_path}")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\n[Early Stopping Triggered] Validation ROC-AUC did not improve for {args.patience} epochs. Stopping training.")
                break
                
    # BLOCK 9: TRAINING CURVES PLOTTING
    plot_training_curves(train_losses, val_losses, val_aucs, val_aps, args.plot_path)
            
    # BLOCK 10: TEST EVALUATION
    print("\nTraining complete. Loading best model for final evaluation on test set...")
    if os.path.exists(args.model_path):
        model.load_state_dict(torch.load(args.model_path))
    
    _, test_auc, test_ap = evaluate(model, test_data)
    print(f"=== Final Test Metrics ===")
    print(f"Test ROC-AUC: {test_auc:.4f}")
    print(f"Test PR-AUC (AP): {test_ap:.4f}")
    print("==========================")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train HeteroGNN on PrimeKG for Link Prediction")
    parser.add_argument('--data_path', type=str, default=RAW_DATA_PATH, help="Path to raw primekg.tab")
    parser.add_argument('--model_path', type=str, default=MODEL_CHECKPOINT_PATH, help="Path to save model checkpoint")
    parser.add_argument('--plot_path', type=str, default=TRAINING_PLOT_PATH, help="Path to save loss and metrics plot")
    parser.add_argument('--embed_dim', type=int, default=EMBEDDING_DIM, help="Embedding dimension for node features")
    parser.add_argument('--hidden_dim', type=int, default=HIDDEN_DIM, help="Hidden channel dimension")
    parser.add_argument('--out_dim', type=int, default=OUT_DIM, help="Output channel dimension")
    parser.add_argument('--dropout', type=float, default=DROPOUT_RATE, help="Dropout probability")
    parser.add_argument('--lr', type=float, default=LEARNING_RATE, help="Learning rate")
    parser.add_argument('--weight_decay', type=float, default=WEIGHT_DECAY, help="Weight decay")
    parser.add_argument('--epochs', type=int, default=EPOCHS, help="Number of training epochs")
    parser.add_argument('--patience', type=int, default=5, help="Patience epochs for early stopping")
    parser.add_argument('--lr_patience', type=int, default=3, help="Patience epochs for learning rate scheduler")
    parser.add_argument('--val_split', type=float, default=VAL_SPLIT, help="Validation split size")
    parser.add_argument('--test_split', type=float, default=TEST_SPLIT, help="Test split size")
    
    args = parser.parse_args()
    train_pipeline(args)
