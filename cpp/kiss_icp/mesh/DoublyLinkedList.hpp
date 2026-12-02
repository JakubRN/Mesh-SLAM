// MIT License
//
// Copyright (c) 2022 Ignacio Vizzo, Tiziano Guadagnino, Benedikt Mersch, Cyrill
// Stachniss.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#pragma once

#include <cstddef>
#include <cstdio>

namespace kiss_icp::mesh {

/// Circular doubly-linked list with fixed capacity, stored in a contiguous array.
/// Used for maintaining ordered edge lists around vertices in the mesh.
/// The list supports efficient insertion at both ends and value-based removal.
///
/// @tparam T Element type (typically size_t for edge IDs)
/// @tparam CAPACITY Maximum number of elements the list can hold
template <class T, size_t CAPACITY>
class DoublyLinkedList {
    static constexpr size_t kArrayCapacity = CAPACITY + 1;

    T array_[kArrayCapacity];
    size_t begin_index_ = kArrayCapacity / 2;
    size_t size_ = 0;
    size_t end_index_ = kArrayCapacity / 2 - 1;

    static void incrementIndex(size_t &ind) { ind = (ind + 1) % kArrayCapacity; }

    static void decrementIndex(size_t &ind) { ind = (ind == 0) ? (kArrayCapacity - 1) : ind - 1; }

public:
    //--------------------------------------------------------------------------
    // Iterator classes
    //--------------------------------------------------------------------------
    class BaseIterator {
    protected:
        size_t index_;

    public:
        explicit BaseIterator(size_t index) : index_(index) {}
        void operator++() { DoublyLinkedList::incrementIndex(index_); }
        void operator--() { DoublyLinkedList::decrementIndex(index_); }
        bool operator!=(const BaseIterator &other) const { return index_ != other.index_; }
        bool operator==(const BaseIterator &other) const { return index_ == other.index_; }
    };

    class Iterator : public BaseIterator {
        DoublyLinkedList *list_;

    public:
        Iterator(DoublyLinkedList *list, size_t index) : BaseIterator(index), list_(list) {}
        T &operator*() { return list_->array_[this->index_]; }
    };

    class ConstIterator : public BaseIterator {
        const DoublyLinkedList *list_;

    public:
        ConstIterator(const DoublyLinkedList *list, size_t index)
            : BaseIterator(index), list_(list) {}
        const T &operator*() const { return list_->array_[this->index_]; }
    };

    //--------------------------------------------------------------------------
    // Iterator access
    //--------------------------------------------------------------------------
    ConstIterator begin() const { return ConstIterator(this, begin_index_); }
    ConstIterator end() const { return ConstIterator(this, (end_index_ + 1) % kArrayCapacity); }
    Iterator begin() { return Iterator(this, begin_index_); }
    Iterator end() { return Iterator(this, (end_index_ + 1) % kArrayCapacity); }

    //--------------------------------------------------------------------------
    // Capacity and access
    //--------------------------------------------------------------------------
    size_t size() const { return size_; }

    T &front() { return array_[begin_index_]; }
    const T &front() const { return array_[begin_index_]; }

    T &back() { return array_[end_index_]; }
    const T &back() const { return array_[end_index_]; }

    //--------------------------------------------------------------------------
    // Modifiers
    //--------------------------------------------------------------------------
    bool push_back(const T &obj) {
        const auto new_size = size_ + 1;
        if (new_size > kArrayCapacity) {
            printf("DoublyLinkedList: maximum size exceeded\n");
            return false;
        }
        incrementIndex(end_index_);
        array_[end_index_] = obj;
        size_ = new_size;
        return true;
    }

    void pop_back() {
        if (size_ == 0) return;
        decrementIndex(end_index_);
        --size_;
    }

    bool push_front(const T &obj) {
        const auto new_size = size_ + 1;
        if (new_size > kArrayCapacity) {
            printf("DoublyLinkedList: maximum size exceeded\n");
            return false;
        }
        decrementIndex(begin_index_);
        array_[begin_index_] = obj;
        size_ = new_size;
        return true;
    }

    void pop_front() {
        if (size_ == 0) return;
        incrementIndex(begin_index_);
        --size_;
    }

    /// Remove the first occurrence of 'value' from the list
    /// @return true if value was found and removed, false otherwise
    bool removeValue(const T &value) {
        auto front_ind = begin_index_;
        auto back_ind = end_index_;
        if (size_ == 0) return false;

        while (front_ind != back_ind) {
            if (shiftElements(front_ind, value, back_ind)) {
                --size_;
                return true;
            }
            decrementIndex(back_ind);
            if (front_ind == back_ind) break;
            incrementIndex(front_ind);
        }

        if (shiftElements(front_ind, value, back_ind)) {
            --size_;
            return true;
        }
        return false;
    }

    /// Insert 'value' between two existing adjacent elements 'first' and 'second'
    /// If first and second are at the wrap-around boundary, push_back is used
    /// @return true if insertion succeeded, false if first/second not found adjacent
    bool addValueBetween(const T &value, const T &first, const T &second) {
        auto front_ind = begin_index_;
        auto back_ind = end_index_;

        // Check wrap-around case: front and back are first/second
        if ((array_[front_ind] == first || array_[front_ind] == second) &&
            (array_[back_ind] == first || array_[back_ind] == second)) {
            push_back(value);
            return true;
        }

        if (size_ == 0) return false;

        while (front_ind != back_ind) {
            if (array_[front_ind] == first || array_[front_ind] == second) {
                auto lookahead_ind = front_ind;
                auto tmp_value = array_[front_ind];
                array_[front_ind] = value;
                decrementIndex(begin_index_);
                ++size_;
                while (lookahead_ind != begin_index_) {
                    decrementIndex(lookahead_ind);
                    auto tmp = array_[lookahead_ind];
                    array_[lookahead_ind] = tmp_value;
                    tmp_value = tmp;
                }
                return true;
            } else if (array_[back_ind] == first || array_[back_ind] == second) {
                auto lookahead_ind = back_ind;
                auto tmp_value = array_[back_ind];
                array_[back_ind] = value;
                incrementIndex(end_index_);
                ++size_;
                while (lookahead_ind != end_index_) {
                    incrementIndex(lookahead_ind);
                    auto tmp = array_[lookahead_ind];
                    array_[lookahead_ind] = tmp_value;
                    tmp_value = tmp;
                }
                return true;
            }
            decrementIndex(back_ind);
            if (front_ind == back_ind) break;
            incrementIndex(front_ind);
        }
        return false;
    }

private:
    /// Helper for removeValue: shifts elements to fill the gap if value is found
    bool shiftElements(const size_t &front_ind, const T &value, const size_t &back_ind) {
        if (array_[front_ind] == value) {
            auto tmp_index = front_ind;
            auto lookahead_ind = front_ind;
            while (tmp_index != begin_index_) {
                decrementIndex(lookahead_ind);
                array_[tmp_index] = array_[lookahead_ind];
                decrementIndex(tmp_index);
            }
            incrementIndex(begin_index_);
            return true;
        } else if (array_[back_ind] == value) {
            auto tmp_index = back_ind;
            auto lookahead_ind = back_ind;
            while (tmp_index != end_index_) {
                incrementIndex(lookahead_ind);
                array_[tmp_index] = array_[lookahead_ind];
                incrementIndex(tmp_index);
            }
            decrementIndex(end_index_);
            return true;
        }
        return false;
    }
};

}  // namespace kiss_icp::mesh
