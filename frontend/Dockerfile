# Stage 1: Build the React application
FROM node:18-alpine as builder

WORKDIR /app

# Copy package management files
COPY frontend/package.json frontend/package-lock.json* ./

# Install dependencies
RUN npm ci || npm install

# Copy source files
COPY frontend/ ./

# Build the application
RUN npm run build

# Stage 2: Serve with Nginx
FROM nginx:alpine

# Copy built assets from builder
COPY --from=builder /app/dist /usr/share/nginx/html

# Expose standard port
EXPOSE 80

CMD ["nginx", "-g", "daemon off;"]