# -*- coding: utf-8 -*-
import datetime
from pyspark import SparkConf, SparkContext

# ==========================================
# 0. KHỞI TẠO SPARK VÀ LOAD DỮ LIỆU CHUNG
# ==========================================
conf = SparkConf().setAppName("MovieLensAnalysis")
sc = SparkContext(conf=conf)

# THÊM DÒNG NÀY ĐỂ GIẢM LOG
sc.setLogLevel("ERROR")

# Đọc file 1 lần duy nhất
movies_raw = sc.textFile("/user/cloudera/movielens/movies.txt")
ratings_raw = sc.textFile("/user/cloudera/movielens/ratings_*.txt")
users_raw = sc.textFile("/user/cloudera/movielens/users.txt")
occ_raw = sc.textFile("/user/cloudera/movielens/occupation.txt")

# Parse dữ liệu và Cache lại vì được dùng lặp đi lặp lại qua nhiều bài
parsed_movies = movies_raw.map(lambda x: x.split(",")).cache()
parsed_ratings = ratings_raw.map(lambda x: x.split(",")).cache()
parsed_users = users_raw.map(lambda x: x.split(",")).cache()

# Broadcast Dictionaries dùng chung cho toàn chương trình
movie_dict = sc.broadcast(parsed_movies.map(lambda x: (x[0], x[1])).collectAsMap())
genre_dict = sc.broadcast(parsed_movies.map(lambda x: (x[0], x[2].split("|"))).collectAsMap())
occ_dict = sc.broadcast(occ_raw.map(lambda x: x.split(",")).map(lambda x: (x[0], x[1])).collectAsMap())

print("\n" + "="*50 + "\n")

# ==========================================
# BÀI 1: TÍNH ĐIỂM TRUNG BÌNH MỖI PHIM
# ==========================================
# (MovieID, (Rating, 1))
movie_rating_pairs = parsed_ratings.map(lambda x: (x[1], (float(x[2]), 1)))
movie_totals = movie_rating_pairs.reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1]))
movie_stats = movie_totals.mapValues(lambda v: (v[0] / v[1], v[1])).cache() # Cache nếu muốn tái sử dụng

popular_movies = movie_stats.filter(lambda x: x[1][1] >= 5)
if not popular_movies.isEmpty():
    top_movie = popular_movies.sortBy(lambda x: x[1][0], ascending=False).first()

for movie_id, (avg_rating, total_reviews) in movie_stats.collect():
    movie_name = movie_dict.value.get(movie_id, "Unknown Movie")
    print("{0} | Average rating: {1} (Total ratings: {2})".format(movie_name, round(avg_rating, 2), total_reviews))

if not popular_movies.isEmpty():
    print("\nBest movie: {0}, Average rating: {1}, Total ratings: {2}".format(
        movie_dict.value.get(top_movie[0]), round(top_movie[1][0], 2), top_movie[1][1]))

print("\n" + "="*50 + "\n")

# ==========================================
# BÀI 2: TRUNG BÌNH THEO THỂ LOẠI
# ==========================================
def explode_genres(row):
    movie_id, rating = row[1], float(row[2])
    genres = genre_dict.value.get(movie_id, [])
    return [(g, (rating, 1)) for g in genres]

genre_stats = parsed_ratings.flatMap(explode_genres) \
    .reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1])) \
    .mapValues(lambda v: (round(v[0] / v[1], 2), v[1])) \
    .sortBy(lambda x: x[1][0], ascending=False)

for genre, (avg, count) in genre_stats.collect():
    print("{0} | Average ratings: {1} (Total ratings: {2})".format(genre, avg, count))

print("\n" + "="*50 + "\n")

# ==========================================
# CÁCH MỚI: TỐI ƯU HÓA BẰNG BROADCAST USERS (THAY VÌ JOIN RDD)
# ==========================================
def get_age_group(age_str):
    age = int(age_str)
    if age <= 18: return "0-18"
    elif age <= 35: return "18-35"
    elif age <= 50: return "35-50"
    else: return "50+"

# 1. Tạo Map thông tin User và Broadcast nó
user_info_map = parsed_users.map(lambda x: (
    x[0], # Key: UserID
    (x[1].upper(), get_age_group(x[2]), occ_dict.value.get(x[3], "Unknown")) # Value: (Gender, AgeGroup, OccName)
)).collectAsMap()

# Broadcast từ điển user này đi toàn hệ thống
user_dict = sc.broadcast(user_info_map)

# ==========================================
# BÀI 3: ĐIỂM TRUNG BÌNH THEO GIỚI TÍNH
# ==========================================
def map_gender_stats(x):
    # x từ parsed_ratings: [UserID, MovieID, Rating, Timestamp]
    user_id, movie_id, rating = x[0], x[1], float(x[2])
    
    # Tra cứu thông tin giới tính từ Broadcast Dictionary với O(1)
    # Nếu không thấy user, mặc định là ('M', '', '') để tránh lỗi
    user_info = user_dict.value.get(user_id, ('M', 'Unknown', 'Unknown'))
    gender = user_info[0] 
    
    if gender == 'M': return (movie_id, (rating, 1, 0, 0))
    else: return (movie_id, (0, 0, rating, 1))

def format_gender_output(x):
    movie_id, (sum_m, cnt_m, sum_f, cnt_f) = x
    movie_name = movie_dict.value.get(movie_id, "Unknown")
    avg_m = round(sum_m / cnt_m, 2) if cnt_m > 0 else "N/A"
    avg_f = round(sum_f / cnt_f, 2) if cnt_f > 0 else "N/A"
    return "%s | Male: %s, Female: %s" % (movie_name, avg_m, avg_f)

movie_gender_totals = parsed_ratings.map(map_gender_stats) \
    .reduceByKey(lambda a, b: (a[0]+b[0], a[1]+b[1], a[2]+b[2], a[3]+b[3])) \
    .map(format_gender_output)

for line in movie_gender_totals.collect():
    print(line)

print("\n" + "="*50 + "\n")

# ==========================================
# BÀI 4: ĐIỂM TRUNG BÌNH THEO ĐỘ TUỔI
# ==========================================
def map_age_stats(x):
    user_id, movie_id, rating = x[0], x[1], float(x[2])
    user_info = user_dict.value.get(user_id, ('', 'Unknown', ''))
    age_group = user_info[1]
    
    # Key mới: (MovieID, AgeGroup)
    return ((movie_id, age_group), (rating, 1))

def format_age_output(x):
    movie_id, stats_iterable = x
    movie_name = movie_dict.value.get(movie_id, "Unknown")
    stats_str = ", ".join(["%s: %s" % (grp, avg) for grp, avg in stats_iterable])
    return "%s | %s" % (movie_name, stats_str)

ex4_output = parsed_ratings.map(map_age_stats) \
    .reduceByKey(lambda a, b: (a[0]+b[0], a[1]+b[1])) \
    .map(lambda x: (x[0][0], (x[0][1], round(x[1][0]/x[1][1], 2)))) \
    .groupByKey().mapValues(list).map(format_age_output)

for line in ex4_output.collect():
    print(line)

print("\n" + "="*50 + "\n")

# ==========================================
# BÀI 5: ĐIỂM TRUNG BÌNH THEO NGHỀ NGHIỆP
# ==========================================
def map_occ_stats(x):
    user_id, movie_id, rating = x[0], x[1], float(x[2])
    user_info = user_dict.value.get(user_id, ('', '', 'Unknown'))
    occ_name = user_info[2]
    
    return ((movie_id, occ_name), (rating, 1))

def format_occ_output(x):
    movie_id, stats_iterable = x
    movie_name = movie_dict.value.get(movie_id, "Unknown")
    stats_str = ", ".join(["%s: %s" % (occ, avg) for occ, avg in stats_iterable])
    return "%s | %s" % (movie_name, stats_str)

ex5_output = parsed_ratings.map(map_occ_stats) \
    .reduceByKey(lambda a, b: (a[0]+b[0], a[1]+b[1])) \
    .map(lambda x: (x[0][0], (x[0][1], round(x[1][0]/x[1][1], 2)))) \
    .groupByKey().mapValues(list).map(format_occ_output)

for line in ex5_output.collect():
    print(line)

print("\n" + "="*50 + "\n")

# ==========================================
# BÀI 6: ĐIỂM TRUNG BÌNH THEO NĂM (DỰA VÀO TIMESTAMP)
# ==========================================
def extract_year(ts_str):
    try: return str(datetime.datetime.fromtimestamp(int(ts_str)).year)
    except: return "Unknown"

def format_year_output(x):
    movie_id, stats = x
    movie_name = movie_dict.value.get(movie_id, "Unknown")
    stats_sorted = sorted(stats, key=lambda item: item[0])
    stats_str = ", ".join(["{0}: {1}".format(year, avg) for year, avg in stats_sorted])
    return "{0} | {1}".format(movie_name, stats_str)

ex6_output = parsed_ratings.map(lambda x: ((x[1], extract_year(x[3])), (float(x[2]), 1))) \
    .filter(lambda x: x[0][1] != "Unknown") \
    .reduceByKey(lambda a, b: (a[0]+b[0], a[1]+b[1])) \
    .map(lambda x: (x[0][0], (x[0][1], round(x[1][0]/x[1][1], 2)))) \
    .groupByKey().mapValues(list).map(format_year_output)

for line in ex6_output.collect():
    print(line)

print("\n" + "="*50 + "\n")

# Dọn dẹp
sc.stop()