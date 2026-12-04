import hashlib

if __name__ == '__main__':
    content = "黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒黑马很棒"
    id = hashlib.md5(content.encode("utf-8")).hexdigest()
    print(id)
    print(len(id))


    content = "黑马很棒."
    id = hashlib.md5(content.encode("utf-8")).hexdigest()
    print(id)
    print(len(id))