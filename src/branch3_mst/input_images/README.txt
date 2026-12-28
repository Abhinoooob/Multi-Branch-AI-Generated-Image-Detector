You can use your OWN images.

Examples:

1) Single image:
   python infer.py --input "input_images/photo.jpg" ...

2) Whole folder:
   python infer.py --input "input_images/my_test_set" ... --recursive

3) Known Real-only test:
   put real images under input_images/real/
   then run scripts/test_real_100.sh

4) Known AI-only test:
   put AI-generated images under input_images/ai/
   then run scripts/test_ai_100.sh
