import unittest
from app import app, labels, predicted


class DigitTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_report(self):
        data = self.client.get('/metrics').json
        self.assertEqual(data['test'], len(labels))
        self.assertEqual(data['correct'], int((predicted == labels).sum()))
        self.assertEqual(sum(map(sum, data['matrix'])), len(labels))

    def test_mistake(self):
        item = self.client.get('/sample/0?errors').json
        result = self.client.post('/predict', json=item).json
        scores = result['scores']
        self.assertAlmostEqual(sum(scores), 1, places=5)
        self.assertNotEqual(scores.index(max(scores)), item['label'])
        self.assertEqual(len(result['heat']), 8)
        for row in result['heat']:
            self.assertEqual(len(row), 8)
            self.assertTrue(all(0 <= v <= 1 for v in row))

    def test_invalid(self):
        for pixels in ([], [[0]*8]*8, [[2]*8]*8, None):
            self.assertEqual(self.client.post('/predict', json={'pixels': pixels}).status_code, 400)



class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_device(self):
        from app import net
        self.assertEqual(self.client.get('/system').json['device'], str(next(net.parameters()).device))

    def test_limits(self):
        for value in (True, '0', -1, float('nan'), float('inf')):
            self.assertEqual(self.client.post('/predict', json={'pixels': [[value]*8]*8}).status_code, 400)
        self.assertEqual(self.client.post('/predict', json={'pixels': 'x'*17000}).status_code, 413)
        self.assertEqual(self.client.post('/predict', data='x').status_code, 415)

    def test_report_accuracy(self):
        data = self.client.get('/metrics').json
        self.assertEqual(data['reports']['cnn']['accuracy'], data['correct']/data['test'])
        self.assertEqual(data['reports']['logistic']['accuracy'], data['baseline'])
        self.assertEqual(sum(row[i] for i, row in enumerate(data['matrix'])), data['correct'])
