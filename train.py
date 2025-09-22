# train_and_predict.py

import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['PADDLE_DOWNLOAD_BASE'] = 'https://paddle-hapi.bj.bcebos.com'
import paddle
from paddle.io import Dataset, DataLoader
from paddlenlp.transformers import BertTokenizer, BertForTokenClassification
from paddlenlp.metrics import ChunkEvaluator
from tqdm import tqdm
import numpy as np
from paddlenlp.transformers import BertTokenizer
#from transformers import BertTokenizerFast
# ========================
# ⚙️ 配置参数
# ========================
MODEL_NAME = "bert-base-chinese"
NUM_EPOCHS = 3
BATCH_SIZE = 16
MAX_LEN = 128
LR = 2e-5
#DEVICE = "gpu" if paddle.device.is_compiled_with_cuda() else "cpu"
#paddle.set_device(DEVICE)
DEVICE = "cpu"
paddle.set_device(DEVICE)
print(f"✅ 使用设备: {DEVICE}")
DATA_DIR = "data"
TRAIN_PATH = os.path.join(DATA_DIR, "medical.train")
DEV_PATH = os.path.join(DATA_DIR, "medical.dev")
TEST_PATH = os.path.join(DATA_DIR, "medical.test")
MODEL_SAVE_DIR = "saved_model"

os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
# ========================
# 📖 读取 BIO 数据
# ========================
def read_data(file_path):
    sentences, labels = [], []
    sentence, label = [], []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line == "":
                if sentence:
                    sentences.append(sentence)
                    labels.append(label)
                    sentence, label = [], []
            else:
                parts = line.split()
                if len(parts) == 2:
                    word, tag = parts
                    sentence.append(word)
                    label.append(tag)
                else:
                    print(f"⚠️ 跳过非法行: {line}")
        # 最后一句
        if sentence:
            sentences.append(sentence)
            labels.append(label)
    return sentences, labels

# ========================
# 🏷️ 构建标签映射
# ========================
def create_label_map(labels):
    unique_labels = sorted(list(set(l for seq in labels for l in seq)))
    label2id = {label: idx for idx, label in enumerate(unique_labels)}
    id2label = {idx: label for label, idx in label2id.items()}
    return label2id, id2label

# ========================
# 🧩 数据预处理 & 对齐
# ========================
class NERDataset(Dataset):
    def __init__(self, sentences, labels, tokenizer, label2id, max_len=128):
        self.sentences = sentences
        self.labels = labels
        self.tokenizer = tokenizer
        self.label2id = label2id
        self.max_len = max_len

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        sentence = self.sentences[idx]
        label_seq = self.labels[idx]

        encoded = self.tokenizer(
        sentence,
        is_split_into_words=True,
        max_length=self.max_len,
        truncation=True,
        padding='max_length',
        return_attention_mask=True,
        return_token_type_ids=False,
        return_tensors='pd'
    )

        # 获取 input_ids 并转为 numpy 用于 token 对齐
        input_ids_np = encoded['input_ids'].squeeze(0).numpy()
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids_np)

        aligned_labels = []
        word_idx = 0

        for token in tokens:
            if token in ['[CLS]', '[SEP]', '[PAD]']:
                aligned_labels.append(-100)
            else:
                if word_idx < len(label_seq):
                    aligned_labels.append(self.label2id[label_seq[word_idx]])
                    word_idx += 1
                else:
                    aligned_labels.append(-100)

    # 返回时，确保 input_ids 和 attention_mask 都是 [seq_len] 形状
        return {
        'input_ids': paddle.to_tensor(input_ids_np, dtype='int64'),  # [128]
        'attention_mask': encoded['attention_mask'].squeeze(0),      # [128]
        'labels': paddle.to_tensor(aligned_labels, dtype='int64')    # [128]
    }

# ========================
# 🚀 训练函数
# ========================
def train(model, train_loader, dev_loader, optimizer, evaluator, label2id, id2label):
    best_f1 = 0.0
    for epoch in range(NUM_EPOCHS):
        model.train()
        total_loss = 0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{NUM_EPOCHS}")

        for batch in progress_bar:
            input_ids = batch['input_ids']        # [B, L]
            attention_mask = batch['attention_mask']  # [B, L]
            labels = batch['labels']              # [B, L]

            outputs = model(input_ids, attention_mask=attention_mask)
            logits = outputs[0] if isinstance(outputs, tuple) else outputs  # [B, L, C]

            # 调试打印（训练初期可开启，稳定后可注释）
            # print(f"input_ids: {input_ids.shape}, labels: {labels.shape}, logits: {logits.shape}")

            # 展平计算损失
            logits_flat = logits.reshape([-1, len(label2id)])  # [B*L, C]
            labels_flat = labels.reshape([-1])                 # [B*L]

            loss = paddle.nn.functional.cross_entropy(
                logits_flat,
                labels_flat,
                ignore_index=-100
            )

            loss.backward()
            optimizer.step()
            optimizer.clear_grad()

            total_loss += loss.item()
            progress_bar.set_postfix({'loss': f"{loss.item():.4f}"})

        # ... 后面不变 ...

        avg_loss = total_loss / len(train_loader)
        print(f"✅ Epoch {epoch + 1} - 平均损失: {avg_loss:.4f}")

        # 验证
        f1 = evaluate(model, dev_loader, evaluator, id2label)
        print(f"🧪 验证集 F1: {f1:.4f}")

        # 保存最佳模型
        if f1 > best_f1:
            best_f1 = f1
            paddle.save(model.state_dict(), os.path.join(MODEL_SAVE_DIR, "best_model.pdparams"))
            tokenizer.save_pretrained(MODEL_SAVE_DIR)
            print(f"🎉 保存最佳模型 (F1={best_f1:.4f})")

# ========================
# 🧪 评估函数
# ========================
def evaluate(model, data_loader, evaluator, id2label):
    model.eval()
    evaluator.reset()

    with paddle.no_grad():
        for batch in data_loader:
            input_ids = batch['input_ids']
            attention_mask = batch['attention_mask']
            labels = batch['labels']

            outputs = model(input_ids, attention_mask=attention_mask)
            logits = outputs[0]
            predictions = logits.argmax(axis=-1)

            # 忽略 -100 的标签
            mask = (labels != -100)
            pred_labels = predictions[mask].cpu().numpy().tolist()
            true_labels = labels[mask].cpu().numpy().tolist()

            # 转换为标签字符串（ChunkEvaluator 需要字符串）
            pred_labels_str = [id2label.get(x, "O") for x in pred_labels]
            true_labels_str = [id2label.get(x, "O") for x in true_labels]

            # 更新评估器（需要按句子分组，这里简化为全序列）
            evaluator.update([pred_labels_str], [true_labels_str])

    precision, recall, f1 = evaluator.accumulate()
    return f1

# ========================
# 🔮 预测函数
# ========================
def predict_entities(sentence, model, tokenizer, id2label, max_len=128):
    model.eval()
    words = list(sentence)

    encoded = tokenizer(
        words,
        is_split_into_words=True,
        max_length=max_len,
        truncation=True,
        padding=True,
        return_tensors='pd'
    )

    with paddle.no_grad():
        outputs = model(encoded['input_ids'], attention_mask=encoded['attention_mask'])
        logits = outputs[0]
        predictions = logits.argmax(axis=-1).squeeze(0).cpu().numpy()

    # 手动对齐预测结果
    input_ids = encoded['input_ids'].squeeze(0).numpy()
    tokens = tokenizer.convert_ids_to_tokens(input_ids)
    pred_labels = []
    word_idx = 0

    for token in tokens:
        if token in ["[CLS]", "[SEP]", "[PAD]"]:
            pred_labels.append("PAD")
        else:
            if word_idx < len(sentence):
                pred_labels.append(id2label[predictions[word_idx]])
                word_idx += 1
            else:
                pred_labels.append("PAD")

    result = []
    for token, label in zip(tokens, pred_labels):
        if token not in ["[CLS]", "[SEP]", "[PAD]"]:
            result.append((token, label))

    print(f"\n📥 输入句子: {sentence}")
    print("🔤 识别结果:")
    print("-" * 40)
    for token, label in result:
        print(f"{token:5} → {label}")
    print("-" * 40)

    return result

# ========================
# 🚦 主程序
# ========================
if __name__ == "__main__":
    # 1. 读取数据
    print("📂 正在加载数据...")
    train_sents, train_labs = read_data(TRAIN_PATH)
    dev_sents, dev_labs = read_data(DEV_PATH)
    test_sents, test_labs = read_data(TEST_PATH)

    # 2. 构建标签映射
    label2id, id2label = create_label_map(train_labs)
    print("🏷️  标签映射:", label2id)

    # 3. 初始化 tokenizer 和 model
    
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    model = BertForTokenClassification.from_pretrained(
        MODEL_NAME,
        num_classes=len(label2id)
    )
    model.config.label2id = label2id
    model.config.id2label = id2label

    # 4. 创建数据集和加载器
    train_dataset = NERDataset(train_sents, train_labs, tokenizer, label2id, MAX_LEN)
    dev_dataset = NERDataset(dev_sents, dev_labs, tokenizer, label2id, MAX_LEN)
    test_dataset = NERDataset(test_sents, test_labs, tokenizer, label2id, MAX_LEN)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    dev_loader = DataLoader(dev_dataset, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

    # 5. 优化器 & 评估器
    optimizer = paddle.optimizer.AdamW(learning_rate=LR, parameters=model.parameters())
    evaluator = ChunkEvaluator(label_list=list(label2id.keys()), suffix=True)

    # 6. 开始训练
    print("\n🚀 开始训练...")
    train(model, train_loader, dev_loader, optimizer, evaluator, label2id, id2label)

    # 7. 加载最佳模型测试
    print("\n🧪 加载最佳模型进行测试...")
    model.set_state_dict(paddle.load(os.path.join(MODEL_SAVE_DIR, "best_model.pdparams")))
    test_f1 = evaluate(model, test_loader, evaluator, id2label)
    print(f"✅ 测试集 F1: {test_f1:.4f}")

    # 8. 预测示例
    print("\n🔮 预测示例:")
    test_sentence = "患者口苦，予复方丁香开胃贴外敷神阙穴，诊断为慢性心功能不全伴功能性消化不良"
    predict_entities(test_sentence, model, tokenizer, id2label)

    # 更多测试句
    examples = [
        "头晕乏力，舌淡脉细，属气血两虚",
        "用小柴胡汤加减治疗少阳证",
        "西医诊断：2型糖尿病；中医辨证：阴虚燥热"
    ]
    for sent in examples:
        predict_entities(sent, model, tokenizer, id2label)