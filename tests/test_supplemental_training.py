import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from tcm_sd_lab.data.supplemental import load_supplemental
from tcm_sd_lab.data.classification import format_input
from tcm_sd_lab.models.decisions import label_hash


class SupplementalTrainingTests(unittest.TestCase):
    def fixture(self, root, role='train', label=0, copies=1):
        folder=root/'data/private/tricm-df/fixture';folder.mkdir(parents=True)
        labels=['气虚证','气虚血瘀证']
        fields={'chief_complaint':'','description':'乏力，舌淡苔白，脉细弱。','detection':''}
        row={'id':'tricm-fixture','role':role,'label':label,'syndrome_label':labels[0],
             **fields,'text':format_input(fields,tuple(fields)),
             'source_dataset':'Shutcm-TCME/TriCMDF','source_revision':'fixture-revision','source_record_number':1}
        payload=''.join(json.dumps(row,ensure_ascii=False)+'\n' for _ in range(copies)).encode()
        (folder/'train.jsonl').write_bytes(payload)
        manifest={'schema_version':1,'status':'admitted_for_exploratory_training','records':copies,
                  'labels':labels,'label_sha256':label_hash(labels),'frozen_split_sha256':'split-hash',
                  'data_file':'train.jsonl','data_sha256':hashlib.sha256(payload).hexdigest(),
                  'source_dataset':'Shutcm-TCME/TriCMDF','source_revision':'fixture-revision',
                  'provenance_basis':'author_declared_clinical_cases_not_independently_verified',
                  'user_accepted_source_uncertainty':True}
        path=folder/'manifest.json'
        path.write_text(json.dumps(manifest,ensure_ascii=False),encoding='utf-8')
        spec={'manifest':path.relative_to(root).as_posix(),'manifest_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        return path,spec,manifest

    def test_no_supplement_preserves_existing_runs(self):
        self.assertEqual(load_supplemental(Path('.'),None,'split-hash'),([],None))

    def test_verified_supplement_only_returns_training_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);_,spec,manifest=self.fixture(root)
            records,actual=load_supplemental(root,spec,'split-hash')
            self.assertEqual(actual,manifest)
            self.assertEqual(len(records),1)
            self.assertEqual(records[0]['label'],0)
            self.assertEqual(records[0]['source_line'],1)
            self.assertTrue(records[0]['source_member'].startswith('tricm-df/'))
            self.assertNotIn('气虚证',records[0]['text'])

    def test_rejects_evaluation_rows_unknown_labels_and_duplicates(self):
        for role,label,copies in [('validation',0,1),('calibration_temperature',0,1),('test',0,1),
                                  ('train',4,1),('train',True,1),('train',0,2)]:
            with self.subTest(role=role,label=label,copies=copies),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);_,spec,_=self.fixture(root,role,label,copies)
                with self.assertRaises(ValueError):load_supplemental(root,spec,'split-hash')

    def test_rejects_changed_content_manifest_and_frozen_role_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path,spec,_=self.fixture(root)
            with self.assertRaises(ValueError):load_supplemental(root,spec,'other-split')
            original=(path.parent/'train.jsonl').read_bytes()
            (path.parent/'train.jsonl').write_bytes(original+b'\n')
            with self.assertRaises(ValueError):load_supplemental(root,spec,'split-hash')
            (path.parent/'train.jsonl').write_bytes(original)
            path.write_bytes(path.read_bytes()+b' ')
            with self.assertRaises(ValueError):load_supplemental(root,spec,'split-hash')

    def test_rejects_unaccepted_provenance_and_escaping_path(self):
        for update in ({'user_accepted_source_uncertainty':False}, {'status':'candidate_pending_review'},
                       {'data_file':'../../outside.jsonl'}, {'records':4},
                       {'provenance_basis':'verified_by_ai'}):
            with self.subTest(update=update),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);path,spec,manifest=self.fixture(root)
                manifest.update(update);path.write_text(json.dumps(manifest),encoding='utf-8')
                spec['manifest_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
                with self.assertRaises(ValueError):load_supplemental(root,spec,'split-hash')


if __name__=='__main__':unittest.main()
