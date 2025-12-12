# compare.py
from datasets import load_dataset
from transformers import pipeline
from sklearn.metrics import accuracy_score
import torch
import random

def run_comparison():
    print("="*80)
    print("Loading Dataset (AG News test[:100])...")
    print("="*80)
    
    # use the same dataset for both methods for fairness
    dataset = load_dataset("ag_news", split="test[:100]")
    ground_truth = dataset['label']
    
    # ========== Naive Baseline ==========
    print("\n" + "="*80)
    print("PART 1: Running Naive Baseline...")
    print("="*80)
    
    keywords = {
        0: ["war", "government", "president", "country", "world"],  # World
        1: ["sport", "game", "team", "win", "cup", "olympic"],      # Sports
        2: ["money", "market", "stock", "business", "company"],     # Business
        3: ["computer", "phone", "software", "technology", "web"]   # Sci/Tech
    }

    naive_predictions = []
    
    for item in dataset:
        text = item['text'].lower()
        pred = -1
        
        # simple keyword matching. limitations for 100 characters does not apply here
        for label, words in keywords.items():
            for word in words:
                if word in text:
                    pred = label
                    break
            if pred != -1:
                break
        
        # choose randomly if no keyword matched
        if pred == -1:
            pred = random.randint(0, 3)
            
        naive_predictions.append(pred)

    naive_acc = accuracy_score(ground_truth, naive_predictions)
    print(f"\n[Naive Baseline Result]")
    print(f"Accuracy: {naive_acc:.4f}")
    
    # ========== AI Pipeline ==========
    print("\n" + "="*80)
    print("PART 2: Running AI Pipeline...")
    print("="*80)
    
    device = 0 if torch.cuda.is_available() else -1
    print(f"Loading AI Model on device: {'GPU' if device==0 else 'CPU'}...")
    
    classifier = pipeline("text-classification", 
                          model="fabriceyhc/bert-base-uncased-ag_news", 
                          device=device)

    ai_predictions = []
    label_map = {"LABEL_0": 0, "LABEL_1": 1, "LABEL_2": 2, "LABEL_3": 3}

    # transfer text to list
    texts = [item['text'] for item in dataset]
    results = classifier(texts, batch_size=8)
    
    for res in results:
        pred_label = label_map[res['label']]
        ai_predictions.append(pred_label)

    ai_acc = accuracy_score(ground_truth, ai_predictions)
    print(f"\n[AI Pipeline Result]")
    print(f"Accuracy: {ai_acc:.4f}")

    # ========== Comparison ==========
    print("\n" + "="*80)
    print("COMPARISON SUMMARY")
    print("="*80)
    print(f"Naive Baseline Accuracy: {naive_acc:.4f}")
    print(f"AI Pipeline Accuracy:    {ai_acc:.4f}")
    print(f"Improvement:             {(ai_acc - naive_acc):.4f} ({(ai_acc - naive_acc)*100:.2f}%p)")
    
    # ========== Case Analysis ==========
    print("\n" + "="*80)
    print("DETAILED CASE ANALYSIS")
    print("="*80)
    
    label_names = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}
    
    # 1. Naive failed but AI succeeded (good case)
    print("\n[Cases where AI succeeded but Naive failed]")
    count = 0
    for i, (text, true_y, naive_y, ai_y) in enumerate(zip(dataset['text'], ground_truth, naive_predictions, ai_predictions)):
        if naive_y != true_y and ai_y == true_y:
            print(f"\nExample {count+1} (Sample #{i}):")
            print(f"Text: {text}")
            print(f"True Label: {label_names[true_y]}")
            print(f"Naive Predicted: {label_names[naive_y]} ✗")
            print(f"AI Predicted: {label_names[ai_y]} ✓")
            print("-" * 70)
            count += 1
            if count >= 5: break
    
    # 2. both failed
    print("\n[Cases where both methods failed]")
    count = 0
    for i, (text, true_y, naive_y, ai_y) in enumerate(zip(dataset['text'], ground_truth, naive_predictions, ai_predictions)):
        if naive_y != true_y and ai_y != true_y:
            print(f"\nExample {count+1} (Sample #{i}):")
            print(f"Text: {text}")
            print(f"True Label: {label_names[true_y]}")
            print(f"Naive Predicted: {label_names[naive_y]} ✗")
            print(f"AI Predicted: {label_names[ai_y]} ✗")
            print("-" * 70)
            count += 1
            if count >= 3: break
    
    # 3. only Naive succeeded (hope this is rare)
    print("\n[Cases where Naive succeeded but AI failed]")
    count = 0
    for i, (text, true_y, naive_y, ai_y) in enumerate(zip(dataset['text'], ground_truth, naive_predictions, ai_predictions)):
        if naive_y == true_y and ai_y != true_y:
            print(f"\nExample {count+1} (Sample #{i}):")
            print(f"Text: {text}")
            print(f"True Label: {label_names[true_y]}")
            print(f"Naive Predicted: {label_names[naive_y]} ✓")
            print(f"AI Predicted: {label_names[ai_y]} ✗")
            print("-" * 70)
            count += 1
            if count >= 3: break
    
    if count == 0:
        print("  (No such cases found)")
    
    print("\n" + "="*80)
    print("Comparison Complete!")
    print("="*80)

if __name__ == "__main__":
    run_comparison()
