import unittest
from types import SimpleNamespace
from pdf2zh.kernel.inline_images import pdf_value

class TestInlineImageSyntax(unittest.TestCase):
    def test_pdf_names_filters_and_nested_decode_parameters(self):
        self.assertEqual(pdf_value(SimpleNamespace(name='RGB')), '/RGB')
        self.assertEqual(pdf_value([SimpleNamespace(name='FlateDecode')]), '[ /FlateDecode ]')
        self.assertEqual(pdf_value({'Predictor':15,'Colors':3,'Columns':7}), '<< /Predictor 15 /Colors 3 /Columns 7 >>')
        self.assertEqual(pdf_value(True), 'true')
        self.assertEqual(pdf_value(SimpleNamespace(name='A B')), '/A#20B')
