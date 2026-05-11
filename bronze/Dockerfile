FROM public.ecr.aws/lambda/python:3.11

# FastF1 needs a writable cache dir; Lambda /tmp is 512MB by default
ENV FASTF1_CACHE=/tmp/fastf1_cache

COPY requirements.txt ${LAMBDA_TASK_ROOT}/
RUN pip install --no-cache-dir --prefer-binary -r ${LAMBDA_TASK_ROOT}/requirements.txt

COPY session_extractor.py ${LAMBDA_TASK_ROOT}/

CMD ["session_extractor.handler"]
