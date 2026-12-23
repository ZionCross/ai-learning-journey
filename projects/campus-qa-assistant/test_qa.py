"""校园问答助手单元测试：python -m unittest test_qa -v"""
import unittest

from qa_assistant import CampusQA, split_chunks, tokenize


class TestTokenize(unittest.TestCase):
    def test_chinese_bigram(self):
        toks = tokenize("图书馆开放")
        self.assertIn("图书", toks)
        self.assertIn("馆", toks)

    def test_english_lower(self):
        self.assertIn("wifi", tokenize("WiFi 密码"))


class TestSplit(unittest.TestCase):
    def test_split_by_heading(self):
        chunks = split_chunks("# 标题\n## 甲\n内容一\n## 乙\n内容二\n")
        self.assertEqual([c.title for c in chunks], ["甲", "乙"])


class TestQA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qa = CampusQA()

    def test_library_question(self):
        ans = self.qa.answer("图书馆几点关门？")
        self.assertIn("图书馆开放时间", ans)

    def test_card_question(self):
        ans = self.qa.answer("校园卡丢了怎么补办，要多少钱？")
        self.assertIn("校园卡补办", ans)

    def test_unknown_question(self):
        ans = self.qa.answer("量子计算机的退相干时间是多少？")
        self.assertIn("没有找到", ans)


if __name__ == "__main__":
    unittest.main()
