import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np
from tcm_sd_lab.data.classification import load_development, encode_input
from tcm_sd_lab.models.decisions import DecisionPipeline


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(x) for x in text]
    def decode(self, ids, **kwargs):
        return ''.join(map(chr,ids))
    def apply_chat_template(self, messages, **kwargs):
        return '|'.join(m['content'] for m in messages)+'|classify:'


class ClassificationTests(unittest.TestCase):
    def test_train_only_labels_class_coverage_and_role_isolation(self):
        roles = ['train','train','train','validation','calibration_temperature','calibration_conformal','quarantined']
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            rows=[{'chief_complaint':str(i),'description':'input','norm_syndrome':v}
                  for i,v in enumerate(['A','B','A','B','A','B','SECRET'])]
            with ZipFile(p/'a.zip','w') as z:
                z.writestr('train.json','\n'.join(json.dumps(r) for r in rows))
            payload='\n'.join(json.dumps({'source_member':'train.json','source_line':i+1,'role':r}) for i,r in enumerate(roles)).encode()
            (p/'split.jsonl').write_bytes(payload)
            limits={'train':2,'validation':1,'calibration_temperature':1,'calibration_conformal':1}
            data,labels=load_development(p/'a.zip',p/'split.jsonl',hashlib.sha256(payload).hexdigest(),limits,42)
            self.assertEqual(labels,('A','B'))
            self.assertEqual({r['label'] for r in data['train']},{0,1})
            selected=[(r['source_member'],r['source_line']) for records in data.values() for r in records]
            self.assertEqual(len(selected),len(set(selected)))
            self.assertNotIn(('train.json',7),selected)
            with self.assertRaises(ValueError):
                load_development(p/'a.zip',p/'split.jsonl','bad',limits,42)
            with self.assertRaises(ValueError):
                load_development(p/'a.zip',p/'split.jsonl',hashlib.sha256(payload).hexdigest(),{'test_blind':1},42)

    def test_detection_input_is_opt_in_and_keeps_default_fields_unchanged(self):
        roles=['train','train','validation']
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            rows=[{'chief_complaint':'主诉文本','description':'病史文本','detection':'检查文本','norm_syndrome':v} for v in ['A','B','A']]
            with ZipFile(p/'a.zip','w') as z:z.writestr('train.json','\n'.join(json.dumps(r) for r in rows))
            payload='\n'.join(json.dumps({'source_member':'train.json','source_line':i+1,'role':r}) for i,r in enumerate(roles)).encode()
            (p/'split.jsonl').write_bytes(payload);sha=hashlib.sha256(payload).hexdigest()
            old,_=load_development(p/'a.zip',p/'split.jsonl',sha,{'train':2,'validation':1},42)
            new,_=load_development(p/'a.zip',p/'split.jsonl',sha,{'train':2,'validation':1},42,
                input_fields=('chief_complaint','description','detection'))
            self.assertEqual(old['train'][0]['text'],'主诉：主诉文本\n病史：病史文本')
            self.assertNotIn('检查文本',old['train'][0]['text'])
            self.assertEqual(new['train'][0]['text'],'主诉：主诉文本\n病史：病史文本\n检查：检查文本')
            with self.assertRaises(ValueError):
                load_development(p/'a.zip',p/'split.jsonl',sha,{'train':2,'validation':1},42,input_fields=('norm_syndrome',))

    def test_input_encoding_has_no_target_parameter_and_keeps_template(self):
        result=encode_input(Tokenizer(),'x'*1000,80)
        self.assertLessEqual(len(result['input_ids']),80)
        self.assertTrue(result['truncated'])
        self.assertTrue(''.join(map(chr,result['input_ids'])).endswith('|classify:'))
        with self.assertRaises(ValueError):
            encode_input(Tokenizer(),'x',1)

    def test_calibration_ranking_and_serialization(self):
        scores=np.array([[3.,1.,0.],[0.,3.,1.],[1.,0.,3.],[2.,1.,0.]])
        y=np.array([0,1,2,1])
        pipeline=DecisionPipeline.fit(('A','B','C'),scores,y,scores[::-1],y[::-1],alpha=.2)
        result=pipeline.predict(scores)
        self.assertEqual(result['probabilities'].shape,(4,3))
        np.testing.assert_allclose(result['probabilities'].sum(axis=1),1)
        np.testing.assert_array_equal(result['order'],np.argsort(-scores,axis=1,kind='stable'))
        self.assertEqual(pipeline.conformal.rank,4)
        restored=DecisionPipeline.from_dict(json.loads(json.dumps(pipeline.to_dict(),allow_nan=False)))
        np.testing.assert_array_equal(result['member'],restored.predict(scores)['member'])
        np.testing.assert_array_equal(result['probabilities'],restored.predict(scores)['probabilities'])
        with self.assertRaises(ValueError):
            restored.predict(np.ones((2,4)))
        with self.assertRaises(ValueError):
            restored.predict(np.array([[np.nan,0,0]]))

    def test_small_calibration_infinite_threshold_roundtrip_and_empty_sets(self):
        p=DecisionPipeline.fit(('A','B'),np.array([[2.,0.]]),np.array([0]),
                                np.array([[2.,0.]]),np.array([0]),alpha=.1)
        q=DecisionPipeline.from_dict(json.loads(json.dumps(p.to_dict(),allow_nan=False)))
        self.assertTrue(np.isinf(q.conformal.threshold))
        result=q.predict(np.array([[0.,2.]]))
        self.assertEqual(int(result['member'].sum()),2)
        self.assertTrue(result['needs_review'][0])
        config=q.to_dict(); config['conformal']['threshold']=0.; config['conformal']['threshold_is_infinite']=False
        empty=DecisionPipeline.from_dict(config).predict(np.array([[0.,0.]]))
        self.assertEqual(int(empty['member'].sum()),0)
        self.assertTrue(empty['needs_review'][0])


if __name__=='__main__': unittest.main()
