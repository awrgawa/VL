'''
Copied from: https://github.com/LisaAnne/Hallucination/blob/master/utils/chair.py

Modified by: Maxlinn

1. adapt calculation of CHAIR-i and CHAIR-s for Python3, supports for both json and jsonl file input.
2. integrate synonyms.txt to make the script standalone.
3. remove machine-translation based metrics BLEU-n, CIDEr, ROGUE
4. add new metric Recall, which represents the node words(i.e. lemmas of objects) coverage overall.
5. add a cache mechanism to make it fast for repetitive evaluations
   (JSON; the original pickle cache is only readable through a strict allow-list loader).
'''


import os
import sys
import nltk
import json
import argparse
import tqdm
import io
import pickle
import hashlib
from collections import defaultdict

import inflect
# from pattern.en import singularize

p = inflect.engine()

def singularize(word):
    return p.singular_noun(word) or word

# copied from: https://github.com/LisaAnne/Hallucination/blob/master/data/synonyms.txt
synonyms_txt = '''
person, girl, boy, man, woman, kid, child, chef, baker, people, adult, rider, children, baby, worker, passenger, sister, biker, policeman, cop, officer, lady, cowboy, bride, groom, male, female, guy, traveler, mother, father, gentleman, pitcher, player, skier, snowboarder, skater, skateboarder, person, woman, guy, foreigner, child, gentleman, caller, offender, coworker, trespasser, patient, politician, soldier, grandchild, serviceman, walker, drinker, doctor, bicyclist, thief, buyer, teenager, student, camper, driver, solider, hunter, shopper, villager
bicycle, bike, bicycle, bike, unicycle, minibike, trike
car, automobile, van, minivan, sedan, suv, hatchback, cab, jeep, coupe, taxicab, limo, taxi
motorcycle, scooter,  motor bike, motor cycle, motorbike, scooter, moped
airplane, jetliner, plane, air plane, monoplane, aircraft, jet, jetliner, airbus, biplane, seaplane
bus, minibus, trolley
train, locomotive, tramway, caboose
truck, pickup, lorry, hauler, firetruck
boat, ship, liner, sailboat, motorboat, dinghy, powerboat, speedboat, canoe, skiff, yacht, kayak, catamaran, pontoon, houseboat, vessel, rowboat, trawler, ferryboat, watercraft, tugboat, schooner, barge, ferry, sailboard, paddleboat, lifeboat, freighter, steamboat, riverboat, battleship, steamship
traffic light, street light, traffic signal, stop light, streetlight, stoplight
fire hydrant, hydrant
stop sign
parking meter
bench, pew
bird, ostrich, owl, seagull, goose, duck, parakeet, falcon, robin, pelican, waterfowl, heron, hummingbird, mallard, finch, pigeon, sparrow, seabird, osprey, blackbird, fowl, shorebird, woodpecker, egret, chickadee, quail, bluebird, kingfisher, buzzard, willet, gull, swan, bluejay, flamingo, cormorant, parrot, loon, gosling, waterbird, pheasant, rooster, sandpiper, crow, raven, turkey, oriole, cowbird, warbler, magpie, peacock, cockatiel, lorikeet, puffin, vulture, condor, macaw, peafowl, cockatoo, songbird
cat, kitten, feline, tabby
dog, puppy, beagle, pup, chihuahua, schnauzer, dachshund, rottweiler, canine, pitbull, collie, pug, terrier, poodle, labrador, doggie, doberman, mutt, doggy, spaniel, bulldog, sheepdog, weimaraner, corgi, cocker, greyhound, retriever, brindle, hound, whippet, husky
horse, colt, pony, racehorse, stallion, equine, mare, foal, palomino, mustang, clydesdale, bronc, bronco
sheep, lamb, ram, lamb, goat, ewe
cow, cattle, oxen, ox, calf, cattle, holstein, heifer, buffalo, bull, zebu, bison 
elephant
bear, panda
zebra
giraffe
backpack, knapsack
umbrella
handbag, wallet, purse, briefcase
tie, bow, bow tie
suitcase, suit case, luggage
frisbee
skis, ski
snowboard
sports ball, ball
kite
baseball bat
baseball glove
skateboard
surfboard, longboard, skimboard, shortboard, wakeboard
tennis racket, racket
bottle
wine glass
cup
fork
knife, pocketknife, knive
spoon
bowl, container
banana
apple
sandwich, burger, sub, cheeseburger, hamburger
orange
broccoli
carrot
hot dog
pizza
donut, doughnut, bagel
cake,  cheesecake, cupcake, shortcake, coffeecake, pancake
chair, seat, stool
couch, sofa, recliner, futon, loveseat, settee, chesterfield 
potted plant, houseplant
bed
dining table, table, desk
toilet, urinal, commode, toilet, lavatory, potty
tv, monitor, televison, television
laptop, computer, notebook, netbook, lenovo, macbook, laptop computer
mouse
remote
keyboard
cell phone, mobile phone, phone, cellphone, telephone, phon, smartphone, iPhone
microwave
oven, stovetop, stove, stove top oven
toaster
sink
refrigerator, fridge, fridge, freezer
book
clock
vase
scissors
teddy bear, teddybear
hair drier, hairdryer
toothbrush
'''


def combine_coco_captions(annotation_path):

    if not os.path.exists('%s/captions_%s2014.json' %(annotation_path, 'val')):
        raise Exception("Please download MSCOCO caption annotations for val set")
    if not os.path.exists('%s/captions_%s2014.json' %(annotation_path, 'train')):
        raise Exception("Please download MSCOCO caption annotations for train set")

    val_caps = json.load(open('%s/captions_%s2014.json' %(annotation_path, 'val')))
    train_caps = json.load(open('%s/captions_%s2014.json' %(annotation_path, 'train')))
    all_caps = {'info': train_caps['info'],
                'licenses': train_caps['licenses'],
                'images': val_caps['images'] + train_caps['images'],
                'annotations': val_caps['annotations'] + train_caps['annotations']}

    return all_caps 

def combine_coco_instances(annotation_path):

    if not os.path.exists('%s/instances_%s2014.json' %(annotation_path, 'val')):
        raise Exception("Please download MSCOCO instance annotations for val set")
    if not os.path.exists('%s/instances_%s2014.json' %(annotation_path, 'train')):
        raise Exception("Please download MSCOCO instance annotations for train set")

    val_instances = json.load(open('%s/instances_%s2014.json' %(annotation_path, 'val')))
    train_instances = json.load(open('%s/instances_%s2014.json' %(annotation_path, 'train')))
    all_instances = {'info': train_instances['info'],
                     'licenses': train_instances['licenses'],
                     'type': train_instances['licenses'],
                     'categories': train_instances['categories'],
                     'images': train_instances['images'] + val_instances['images'],
                     'annotations': val_instances['annotations'] + train_instances['annotations']}

    return all_instances 

class CHAIR(object):

    def __init__(self, coco_path):

        self.imid_to_objects = defaultdict(list) # later become a dict of sets

        self.coco_path = coco_path

        self._init_tables()
        self.get_annotations()

    def _init_tables(self):
        '''Synonym / double-word tables (deterministic, independent of the annotations).'''

        #read in synonyms
        synonyms = synonyms_txt.splitlines()
        synonyms = [s.strip().split(', ') for s in synonyms]
        self.mscoco_objects = [] #mscoco objects and *all* synonyms
        self.inverse_synonym_dict = {}
        for synonym in synonyms:
            self.mscoco_objects.extend(synonym)
            for s in synonym:
                self.inverse_synonym_dict[s] = synonym[0]

        #common 'double words' in MSCOCO that should be treated as a single word
        coco_double_words = ['motor bike', 'motor cycle', 'air plane', 'traffic light', 'street light', 'traffic signal', 'stop light', 'fire hydrant', 'stop sign', 'parking meter', 'suit case', 'sports ball', 'baseball bat', 'baseball glove', 'tennis racket', 'wine glass', 'hot dog', 'cell phone', 'mobile phone', 'teddy bear', 'hair drier', 'potted plant', 'bow tie', 'laptop computer', 'stove top oven', 'hot dog', 'teddy bear', 'home plate', 'train track']
        
        #Hard code some rules for special cases in MSCOCO
        #qualifiers like 'baby' or 'adult' animal will lead to a false fire for the MSCOCO object 'person'.  'baby bird' --> 'bird'.
        animal_words = ['bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'animal', 'cub']
        #qualifiers like 'passenger' vehicle will lead to a false fire for the MSCOCO object 'person'.  'passenger jet' --> 'jet'.
        vehicle_words = ['jet', 'train']
        
        #double_word_dict will map double words to the word they should be treated as in our analysis
        
        self.double_word_dict = {}
        for double_word in coco_double_words:
            self.double_word_dict[double_word] = double_word
        for animal_word in animal_words:
            self.double_word_dict['baby %s' %animal_word] = animal_word
            self.double_word_dict['adult %s' %animal_word] = animal_word
        for vehicle_word in vehicle_words:
            self.double_word_dict['passenger %s' %vehicle_word] = vehicle_word
        self.double_word_dict['bow tie'] = 'tie'
        self.double_word_dict['toilet seat'] = 'toilet'
        self.double_word_dict['wine glas'] = 'wine glass'

    @classmethod
    def from_imid_to_objects(cls, imid_to_objects, coco_path=None):
        '''Build an evaluator from precomputed ground-truth objects without COCO files.'''
        self = cls.__new__(cls)
        self.coco_path = coco_path
        self._init_tables()
        self.imid_to_objects = {int(k): set(v) for k, v in imid_to_objects.items()}
        return self

    def save_cache(self, path):
        '''Write the ground-truth objects as JSON (atomic; safe under concurrent runs).'''
        payload = {'format': CACHE_FORMAT,
                   'imid_to_objects': {str(k): sorted(v) for k, v in self.imid_to_objects.items()}}
        tmp = '%s.%d.tmp' % (path, os.getpid())
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(payload, f)
        os.replace(tmp, path)

    @classmethod
    def load_cache(cls, path):
        with open(path, encoding='utf-8') as f:
            payload = json.load(f)
        if not isinstance(payload, dict) or payload.get('format') != CACHE_FORMAT:
            raise ValueError('%s is not a CHAIR JSON cache' % path)
        return cls.from_imid_to_objects(payload['imid_to_objects'])

    def _load_generated_captions_into_evaluator(self, cap_file, image_id_key, caption_key):

        '''
        Meant to save time so imid_to_objects does not always need to be recomputed.
        '''
        #Read in captions        
        self.caps, self.eval_imids = load_generated_captions(cap_file, image_id_key, caption_key)
        assert len(self.caps) == len(self.eval_imids)
        

    def caption_to_words(self, caption):
    
        '''
        Input: caption
        Output: MSCOCO words in the caption
        '''
    
        #standard preprocessing
        words = nltk.word_tokenize(caption.lower())
        words = [singularize(w) for w in words]
        #p = inflect.engine()
        #words = [p.singular_noun(w) for w in words]
        #replace double words
        i = 0
        double_words = []
        idxs = []
        while i < len(words):
           double_word = ' '.join(words[i:i+2])
           if double_word in self.double_word_dict: 
               mapped = self.double_word_dict[double_word]
               # "baby bird" -> "bird", "bow tie" -> "tie": the object is the 2nd token
               second = i + 1 < len(words) and mapped == words[i+1] and mapped != words[i]
               idxs.append(i + 1 if second else i)
               double_words.append(mapped)
               i += 2
           else:
               idxs.append(i)
               double_words.append(words[i])
               i += 1
        words = double_words
    
        #toilet seat is not chair (sentences like "the seat of the toilet" will fire for "chair" if we do not include this line)
        #(idxs must be filtered together with words so they stay aligned)
        if ('toilet' in words) & ('seat' in words):
            kept = [(word, idx) for word, idx in zip(words, idxs) if word != 'seat']
            words = [word for word, _ in kept]
            idxs = [idx for _, idx in kept]
    
        #get synonyms for all words in the caption
        object_set = set(self.mscoco_objects)
        kept = [(word, idx) for word, idx in zip(words, idxs) if word in object_set]
        words = [word for word, _ in kept]
        idxs = [idx for _, idx in kept]
        node_words = []
        for word in words:
            node_words.append(self.inverse_synonym_dict[word])
        #return all the MSCOCO objects in the caption
        return words, node_words, idxs, double_words

    def get_annotations_from_segments(self):
        '''
        Add objects taken from MSCOCO segmentation masks
        '''

        coco_segments = combine_coco_instances(self.coco_path)
        segment_annotations = coco_segments['annotations']
       
        #make dict linking object name to ids
        id_to_name = {} #dict with id to synsets 
        for cat in coco_segments['categories']:
            id_to_name[cat['id']] = cat['name']

        for i, annotation in enumerate(segment_annotations):
            sys.stdout.write("\rGetting annotations for %d/%d segmentation masks" 
                              %(i, len(segment_annotations)))
            imid = annotation['image_id']
            
            node_word = self.inverse_synonym_dict[id_to_name[annotation['category_id']]]
            self.imid_to_objects[imid].append(node_word)
            
        print("\n")

    def get_annotations_from_captions(self):
        '''
        Add objects taken from MSCOCO ground truth captions 
        '''

        coco_caps = combine_coco_captions(self.coco_path)
        caption_annotations = coco_caps['annotations']

        for i, annotation in enumerate(caption_annotations):
            sys.stdout.write('\rGetting annotations for %d/%d ground truth captions' 
                              %(i, len(coco_caps['annotations'])))
            imid = annotation['image_id']
            
            _, node_words, _, _ = self.caption_to_words(annotation['caption'])
            # note here is update, so call get_annotations_from_segments first
            self.imid_to_objects[imid].extend(node_words)
        print("\n")


    def get_annotations(self):

        '''
        Get annotations from both segmentation and captions.  Need both annotation types for CHAIR metric.
        '''
        
        self.get_annotations_from_segments() 
        self.get_annotations_from_captions()
        # deduplicate
        for imid in self.imid_to_objects:
            self.imid_to_objects[imid] = set(self.imid_to_objects[imid])

    def compute_chair(self, cap_file, image_id_key, caption_key, args = None):
        '''
        Given ground truth objects and generated captions, determine which sentences have hallucinated words.
        '''
        self._load_generated_captions_into_evaluator(cap_file, image_id_key, caption_key)
        
        imid_to_objects = self.imid_to_objects
        caps = self.caps
        eval_imids = self.eval_imids
 
        num_caps = 0.
        num_hallucinated_caps = 0.
        hallucinated_word_count = 0.
        coco_word_count = 0.
        
        # :add:
        num_recall_gt_objects = 0.
        num_gt_objects = 0.

        output = {'sentences': []} 
        
        for i in tqdm.trange(len(caps)):
            cap :str = caps[i]
            imid :int = eval_imids[i]
    
            #get all words in the caption, as well as corresponding node word
            words, node_words, idxs, raw_words = self.caption_to_words(cap) 
 
            gt_objects = imid_to_objects[imid]
            cap_dict = {'image_id': imid, 
                        'caption': cap,
                        'mscoco_hallucinated_words': [],
                        'mscoco_gt_words': list(gt_objects),
                        'mscoco_generated_words': list(node_words),
                        'hallucination_idxs': [], 
                        'raw_words': raw_words,
                        'words': words 
                        }

            # :add:
            cap_dict['metrics'] = {'CHAIRs': 0,
                                   'CHAIRi': 0,
                                   'Recall': 0}

            #count hallucinated words
            coco_word_count += len(node_words) 
            hallucinated = False
            
            # add
            recall_gt_objects = set()
            for word, node_word, idx in zip(words, node_words, idxs):
                if node_word not in gt_objects:
                    hallucinated_word_count += 1 
                    cap_dict['mscoco_hallucinated_words'].append((word, node_word))
                    cap_dict['hallucination_idxs'].append(idx)
                    hallucinated = True
                else:
                    recall_gt_objects.add(node_word)

            #count hallucinated caps
            num_caps += 1
            if hallucinated:
               num_hallucinated_caps += 1
            
            # add
            num_gt_objects += len(gt_objects)
            num_recall_gt_objects += len(recall_gt_objects)
    
            cap_dict['metrics']['CHAIRs'] = int(hallucinated)
            cap_dict['metrics']['CHAIRi'] = 0.
            cap_dict['metrics']['Recall'] = 0.
            
            if len(words) > 0:
                cap_dict['metrics']['CHAIRi'] = len(cap_dict['mscoco_hallucinated_words'])/float(len(words))
            
            # add
            if len(gt_objects) > 0:
                cap_dict['metrics']['Recall'] = len(recall_gt_objects) / len(gt_objects)

            output['sentences'].append(cap_dict)

        chair_s = (num_hallucinated_caps/num_caps)
        chair_i = (hallucinated_word_count/coco_word_count)

        recall = num_recall_gt_objects / num_gt_objects

        output['overall_metrics'] = {'CHAIRs': chair_s,
                                     'CHAIRi': chair_i,
                                     'Recall': recall}

        return output 

    def compute_hallucinations(self, imid, cap, args):        
        imid_to_objects = self.imid_to_objects
     
        #get all words in the caption, as well as corresponding node word
        words, node_words, idxs, raw_words = self.caption_to_words(cap) 

        gt_objects = imid_to_objects[imid]
        cap_dict = {
            'mscoco_hallucinated_words': [],
            'mscoco_gt_words': list(gt_objects),
            'mscoco_generated_words': list(node_words),
            'hallucination_idxs': [], 
            'hallucinated_words': 0,
            'recall_words': [],
            'recall_idxs': [],
        }

        for word, node_word, idx in zip(words, node_words, idxs):
            if node_word not in gt_objects:
                cap_dict['hallucinated_words'] += 1
                cap_dict['mscoco_hallucinated_words'].append((word, node_word))
                cap_dict['hallucination_idxs'].append(idx)
            else:
                cap_dict['recall_words'].append((word, node_word))
                cap_dict['recall_idxs'].append(idx)
        
        return cap_dict
    

def load_generated_captions(cap_file, image_id_key:str, caption_key:str):
    #Read in captions        
    # it should be list of dict
    ext = os.path.splitext(cap_file)[-1]
    with open(cap_file, "r") as f:
        caps = [json.loads(line) for line in f]
    # if ext == '.json':
    #     caps = json.load(open(cap_file))
    # elif ext == '.jsonl':
    #     caps = [json.loads(s) for s in open(cap_file)]
    # else:
    #     raise ValueError(f'Unspported extension {ext} for cap_file: {cap_file}')
    
    # list of int
    imids = [obj[image_id_key] for obj in caps]
    
    # list of str
    caps = [obj[caption_key] for obj in caps]
       
    return caps, imids

CACHE_FORMAT = 'inslen-chair-cache-v1'

# SHA-256 of the legacy pickle shipped in this repository (chair.pkl). Its opcodes were
# audited statically (pickletools, no unpickling): the only globals it references are
# __main__.CHAIR, collections.defaultdict and builtins.list.
LEGACY_CHAIR_PKL_SHA256 = '73ce11225febb97df38c5bfad60b3ff6cc25852e9df9a1330673155b4be851c3'

_LEGACY_ALLOWED_GLOBALS = {
    ('collections', 'defaultdict'): defaultdict,
    ('builtins', 'list'): list,
    ('builtins', 'set'): set,
    ('builtins', 'dict'): dict,
}


class _LegacyCHAIRUnpickler(pickle.Unpickler):
    """Allow-list unpickler: resolves nothing except CHAIR and plain containers,
    so a tampered file cannot import or call anything else."""

    def find_class(self, module, name):
        if name == 'CHAIR' and module in ('__main__', 'util.chair', 'chair'):
            return CHAIR
        try:
            return _LEGACY_ALLOWED_GLOBALS[(module, name)]
        except KeyError:
            raise pickle.UnpicklingError('forbidden global in legacy CHAIR pickle: %s.%s' % (module, name))


def load_legacy_chair_pickle(path):
    """Read the legacy chair.pkl through the allow-list, after pinning its SHA-256."""
    with open(path, 'rb') as f:
        raw = f.read()
    if hashlib.sha256(raw).hexdigest() != LEGACY_CHAIR_PKL_SHA256:
        raise RuntimeError(
            '%s does not match the audited legacy chair.pkl (sha256 mismatch); refusing to unpickle it. '
            'Rebuild the cache from the COCO annotations with `python -m util.chair --coco_path <dir> --cache chair.json`.'
            % path)
    legacy =_LegacyCHAIRUnpickler(io.BytesIO(raw)).load()
    if not isinstance(legacy, CHAIR):
        raise RuntimeError('legacy pickle did not contain a CHAIR object')
    evaluator = CHAIR.from_imid_to_objects(legacy.imid_to_objects)
    for attr in ('inverse_synonym_dict', 'double_word_dict'):
        if getattr(legacy, attr, None) != getattr(evaluator, attr):
            print('warning: %s in the legacy pickle differs from the current tables' % attr)
    return evaluator


def load_chair_evaluator(cache_path, legacy_pickle_path=None):
    """Load the CHAIR evaluator from its JSON cache.

    If only the legacy pickle exists it is read through the allow-list loader and
    converted to JSON (atomic write, so concurrent runs are safe). Pickles are never
    loaded with plain ``pickle.load``.
    """
    if os.path.exists(cache_path):
        return CHAIR.load_cache(cache_path)
    if legacy_pickle_path and os.path.exists(legacy_pickle_path):
        evaluator = load_legacy_chair_pickle(legacy_pickle_path)
        try:
            evaluator.save_cache(cache_path)
            print('[chair] converted %s -> %s (JSON); the pickle is no longer needed' % (legacy_pickle_path, cache_path))
        except OSError as exc:
            print('[chair] could not write JSON cache %s: %s' % (cache_path, exc))
        return evaluator
    raise FileNotFoundError(
        'CHAIR cache not found: %s (legacy pickle: %s). Rebuild it with '
        '`python -m util.chair --coco_path <COCO annotations dir> --cache %s`.' % (cache_path, legacy_pickle_path, cache_path))

def save_hallucinated_words(cap_file, cap_dict):
    with open(cap_file, 'w') as f:
        json.dump(cap_dict, f, indent=2, ensure_ascii=False)

def print_metrics(hallucination_cap_dict, quiet=False):
    sentence_metrics = hallucination_cap_dict['overall_metrics']
    
    for k, v in sentence_metrics.items():
        k_str = str(k).ljust(10)
        v_str = f'{v * 100:.01f}'
        print(k_str, v_str, sep=': ')
 
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    
    parser.add_argument("--cap_file", type=str, default='',
                        help="path towards json or jsonl saving image ids and their captions in list of dict.")
    parser.add_argument("--image_id_key", type=str, default="image_id",
                        help="in each dict of cap_file, which key stores image id of coco.")
    parser.add_argument("--caption_key", type=str, default="caption",
                        help="in each dict of cap_file, which key stores caption of the image.")
    
    parser.add_argument("--cache", type=str, default="chair.json",
                        help="JSON cache of the CHAIR ground-truth objects, for fast loading.")
    parser.add_argument("--legacy_pickle", type=str, default="",
                        help="optional legacy chair.pkl to convert (read through an allow-list, sha256-pinned).")
    parser.add_argument("--coco_path", type=str, default='coco_annotations',
                        help="only use for regenerating CHAIR evaluator object, will be ignored if uses cached evaluator.")
    
    parser.add_argument("--save_path", type=str, default="",
                        help="saving CHAIR evaluate and results to json, useful for debugging the caption model.")
    
    args = parser.parse_args()
    
    if args.cache and (os.path.exists(args.cache) or args.legacy_pickle):
        evaluator = load_chair_evaluator(args.cache, args.legacy_pickle or None)
        print(f"loaded evaluator from cache: {args.cache}")
    else:
        print(f"cache not setted or not exist yet, building from scratch...")
        evaluator = CHAIR(args.coco_path)
        if args.cache:
            evaluator.save_cache(args.cache)
            print(f"cached evaluator to: {args.cache}")

    cap_dict = evaluator.compute_chair(args.cap_file, args.image_id_key, args.caption_key) 
    
    print_metrics(cap_dict)
    
    if args.save_path:
        save_hallucinated_words(args.save_path, cap_dict)