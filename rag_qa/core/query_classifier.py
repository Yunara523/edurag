import json
import os
import torch
from torch.utils.data import Dataset,DataLoader
from transformers import BertTokenizer, BertForSequenceClassification, TrainingArguments, Trainer
from base.logger import logger
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
import numpy as np

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.mps.is_available() else "cpu")

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
RAG_QA_PATH = os.path.abspath(os.path.dirname(os.path.abspath(CURRENT_DIR)))
PROJECT_ROOT = os.path.abspath(os.path.dirname(os.path.abspath(RAG_QA_PATH)))

BATCH_SIZE = 32
EPOCHS = 4
LR = 1e-5
WEIGHT_DECAY = 1e-3

"""
    自定义数据集的开发流程
        1- 创建一个类继承自Dataset
        2- 实现如下的3个方法
            2.1- __init__：初始化方法 
            2.2- __len__：获得样本数据的条数
            2.3- __getitem__：根据索引获得对应的样本数据
"""
class ClassifierDataset(Dataset):
    def __init__(self, feature_tensor_list, label_tensor_list):
        """
            feature_tensor_list数据结构如下
            {
            'input_ids': [
                [],
                [],
                []
            ],

            'token_type_ids': [
                [],
                [],
                []
            ],

            'attention_mask': [
                [],
                [],
                []
            ]
            }
        """

        self.feature_tensor_list = feature_tensor_list
        self.label_tensor_list = label_tensor_list
        self.sample_cnt = len(self.label_tensor_list)

    def __len__(self):
        return self.sample_cnt

    def __getitem__(self, index):
        index = min(max(index, 0), self.sample_cnt - 1)

        item = {key:value[index] for key,value in self.feature_tensor_list.items()}
        item["label"] = self.label_tensor_list[index]

        return item

class QueryClassifier:
    def __init__(self,post_train_model_path):

        self.pre_trained_model_path = f"{RAG_QA_PATH}/models/bert-base-chinese"

        self.tokenizer = BertTokenizer.from_pretrained(self.pre_trained_model_path)

        self.post_train_model_path = f"{RAG_QA_PATH}/models/{post_train_model_path}"

        self.model:BertForSequenceClassification = None

        self.label_map = {"通用知识": 0, "专业咨询": 1}

        self.load_model()

    def load_model(self):

        if os.path.exists(self.post_train_model_path):
            self.model = BertForSequenceClassification.from_pretrained(self.post_train_model_path)
            logger.info(f"加载训练好的模型成功，模型路径是：{self.post_train_model_path}")
        else:
            self.model = BertForSequenceClassification.from_pretrained(self.pre_trained_model_path,num_labels=len(self.label_map))
            logger.info(f"加载预训练模型成功，模型路径是：{self.pre_trained_model_path}")

        self.model.to(device=DEVICE)

    def preprocess_data(self,question_list, label_list):
        feature_tensor = self.tokenizer(
            question_list,
            max_length=128,
            truncation=True,
            padding=True,
            return_tensors="pt"
        )

        label_tensor = torch.tensor([self.label_map[label] for label in label_list],dtype=torch.int64)

        """
            feature_tensor的数据结构 {'input_ids': , 'token_type_ids': , 'attention_mask': }
                input_ids：句子分词以后的词索引
                token_type_ids：对应位置的词来自哪条句子
                attention_mask：取值有0和1。0表示是padding填充的词；1表示真实词
        """

        return feature_tensor, label_tensor

    def create_dataset(self,feature_tensor_list, label_tensor):
        return ClassifierDataset(feature_tensor_list,label_tensor)

    def train_model(self,data_file):
        """
        模型训练
        :param data_file: 样本数据路径。
        :return:
        """

        if not os.path.exists(data_file):
            logger.error(f"模型样本数据不存在，传递进来的文件路径：{data_file}")
            raise FileNotFoundError(f"模型样本数据不存在，传递进来的文件路径：{data_file}")

        with open(data_file,mode="r",encoding="UTF-8") as f:
            data_list = [json.loads(line.strip()) for line in f.readlines()]

        unique_data_list = []
        unique_data_set = set()

        for one_data_dict in data_list:
            query_label_tuple = (one_data_dict["query"].strip(), one_data_dict["label"].strip())

            if query_label_tuple in unique_data_set:
                continue

            unique_data_set.add(query_label_tuple)
            unique_data_list.append(query_label_tuple)

        question_list = [data_tuple[0] for data_tuple in unique_data_list]
        label_list = [data_tuple[1] for data_tuple in unique_data_list]

        x_train,x_test,y_train,y_test = train_test_split(question_list, label_list, test_size=0.2, random_state=42, stratify=label_list)

        train_feature_tensor, train_label_tensor = self.preprocess_data(x_train,y_train)
        test_feature_tensor, test_label_tensor = self.preprocess_data(x_test,y_test)

        train_dataset = self.create_dataset(train_feature_tensor, train_label_tensor)
        valid_dataset = self.create_dataset(test_feature_tensor, test_label_tensor)

        training_args = TrainingArguments(
            output_dir="bert_results",
            save_total_limit=1,
            num_train_epochs=EPOCHS,
            per_device_train_batch_size=BATCH_SIZE,
            per_device_eval_batch_size=BATCH_SIZE,
            warmup_steps=500,
            weight_decay=WEIGHT_DECAY,
            logging_dir="./bert_logs",
            logging_steps=20,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            fp16=False,
        )

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=valid_dataset,
            compute_metrics=self.compute_metrics
        )
        trainer.train()

        self.save_model()

        self.evaluate_model(x_test,test_label_tensor)

    def save_model(self):
        os.makedirs(self.post_train_model_path, exist_ok=True)

        """
            了解safe_serialization参数解释：
                含义：是否进行安全的序列化操作。序列化指的是将看的懂的内容转成二进制进行存储
                优点：安全
                缺点：需要额外的消耗资源
        """
        self.model.save_pretrained(self.post_train_model_path, safe_serialization=False)

        self.tokenizer.save_pretrained(self.post_train_model_path)

    def compute_metrics(self,eval_pred):
        """计算评估指标acc"""
        logits, labels = eval_pred

        predictions = np.argmax(logits, axis=-1)
        accuracy = (predictions == labels).mean()
        return {"accuracy": accuracy}

    def evaluate_model(self, x_test, y_labels):
        encodings = self.tokenizer(
            x_test,
            truncation=True,
            padding=True,
            max_length=128,
            return_tensors="pt"
        )
        dataset = self.create_dataset(encodings, y_labels)

        trainer = Trainer(model=self.model)
        predictions = trainer.predict(dataset)

        pred_labels = np.argmax(predictions.predictions, axis=-1)
        true_labels = y_labels

        logger.info("分类报告:")
        logger.info(classification_report(
            true_labels,
            pred_labels,
            target_names=["通用知识", "专业咨询"]
        ))
        logger.info("混淆矩阵:")
        logger.info(confusion_matrix(true_labels, pred_labels))

    def predict_category(self,original_user_query):
        """
        未知数据预测
        :param original_user_query: 用户的原始问题
        :return: 二分类结果
        """

        if self.model is None:
            logger.error("模型未训练或加载")
            return "通用知识"

        encoding = self.tokenizer(
            original_user_query,
            truncation=True,
            padding=True,
            max_length=128,
            return_tensors="pt"
        )

        encoding = {k: v.to(DEVICE) for k, v in encoding.items()}

        with torch.no_grad():
            outputs = self.model(**encoding)
            prediction = torch.argmax(outputs.logits, dim=1).item()

        return "专业咨询" if prediction == 1 else "通用知识"

if __name__ == '__main__':
    qc = QueryClassifier(post_train_model_path="query_classifier_model")

    data_file = PROJECT_ROOT + "/data/model_generic.json"
    train_model = qc.train_model(data_file)

    test_queries = [
        "AI学科的课程大纲是什么",
        "JAVA课程费用多少？",
        "5*9等于多少？",
        "AI培训有哪些老师？",
        "你是人吗",
        "蒙特卡罗树怎么用在风险投资的",
        "transformers有哪些常用的API",
        "大模型学费多少？",
        "大模型学什么？",
        "python大模型学科和智能应用开发有什么区别？"
    ]
    for query in test_queries:
        category = qc.predict_category(query)
        print(f"查询: {query} -> 分类: {category}")

